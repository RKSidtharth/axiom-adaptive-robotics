"""Identify a planar serial chain using only simulated sensor samples."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .robot import xml


def chain(q, length):
    theta = np.cumsum(q, axis=-1)
    return np.cumsum(
        np.stack([np.cos(theta), np.sin(theta)], axis=-1) * length[:, None], axis=-2
    )


def model(length, mass, gain=None, drag=None):
    text = xml(length)
    for i, (size, weight) in enumerate(zip(length, mass)):
        text = text.replace(f'mass="{size}"', f'mass="{weight}"', 1)
        if gain is not None:
            text = text.replace(f'joint="j{i}" kp="40"', f'joint="j{i}" kp="{gain[i]}"')
            text = text.replace('damping=".35"', f'damping="{drag[i]}"', 1)
    return mj.MjModel.from_xml_string(text)


@dataclass
class Reading:
    q: np.ndarray
    v: np.ndarray
    acceleration: np.ndarray
    torque: np.ndarray
    tip: np.ndarray
    target: np.ndarray


class Plant:
    """Hidden parameters stay in the test fixture. The controller never receives the plant."""

    def __init__(self, n, seed):
        rng = np.random.default_rng(seed)
        self.length = 0.65 / n * rng.uniform(0.76, 1.24, n)
        self.mass = self.length * rng.uniform(0.65, 1.6, n)
        self.kp = rng.uniform(31, 48, n)
        self.drag = rng.uniform(0.2, 0.65, n)
        self.m = model(self.length, self.mass, self.kp, self.drag)
        self.d = mj.MjData(self.m)
        self.d.qpos[:] = rng.uniform(-0.85, 0.85, n)
        self.d.ctrl[:] = self.d.qpos
        self.sensor = np.random.default_rng(seed + 850000)
        self.jam = None
        mj.mj_forward(self.m, self.d)

    def read(self):
        d = self.d
        return Reading(
            d.qpos.copy(),
            d.qvel.copy(),
            d.qacc.copy(),
            d.actuator_force.copy(),
            d.site_xpos[0, :2].copy() + self.sensor.normal(0, 0.00001, 2),
            d.ctrl.copy(),
        )

    def fail(self, j):
        self.jam = (j, float(self.d.qpos[j]))
        self.m.actuator_gainprm[j, 0] = 0
        self.m.actuator_biasprm[j, :3] = 0
        self.m.dof_damping[j] = 1e5

    def advance(self, u):
        if (
            u.shape != self.d.qpos.shape
            or not np.isfinite(u).all()
            or np.max(abs(u)) > 1
        ):
            raise ValueError("invalid normalized command")
        d = self.d
        d.ctrl[:] = np.clip(d.qpos + 0.16 * u, -2.7, 2.7)
        mj.mj_step(self.m, d, nstep=40)
        mj.mj_forward(self.m, d)
        return self.read()


def probes(n, seed):
    rng = np.random.default_rng(301000 + seed)
    for u in np.eye(n):
        yield 0.85 * u
        yield -0.85 * u
    for _ in range(2 * n + 10):
        yield rng.uniform(-0.8, 0.8, n)


def inverse_torques(length, mass, readings):
    m = model(length, mass)
    d = mj.MjData(m)
    result = np.empty((len(readings), len(length)))
    for r, out in zip(readings, result):
        d.qpos[:] = r.q
        d.qvel[:] = r.v
        mj.mj_forward(m, d)
        d.qacc[:] = r.acceleration
        mj.mj_rne(m, d, 1, out)
        out += m.dof_armature * r.acceleration
    return result


@dataclass
class Body:
    length: np.ndarray
    mass: np.ndarray
    kp: np.ndarray
    kv: np.ndarray
    drag: np.ndarray
    residual: float
    dynamics: np.ndarray

    def public(self):
        return dict(
            length=self.length.tolist(),
            mass=self.mass.tolist(),
            kp=self.kp.tolist(),
            drag=self.drag.tolist(),
            residual=self.residual,
        )


def identify(readings):
    q, v, tau, targets, tip = [
        np.stack([getattr(r, key) for r in readings])
        for key in ("q", "v", "torque", "target", "tip")
    ]
    n = q.shape[1]
    theta = np.cumsum(q, axis=1)
    X = np.vstack((np.cos(theta), np.sin(theta)))
    if np.linalg.cond(X) > 500 or not np.isfinite(X).all():
        raise ValueError("insufficient excitation")
    length = np.linalg.lstsq(X, tip.T.ravel(), rcond=None)[0]
    if not np.all((length > 0.04) & (length < 0.5)):
        raise ValueError("invalid geometry fit")
    residual = float(np.sqrt(np.mean((chain(q, length)[:, -1] - tip) ** 2)))
    kp, kv = np.array(
        [
            np.linalg.lstsq(
                np.column_stack(((targets - q)[:, i], -v[:, i])), tau[:, i], rcond=None
            )[0]
            for i in range(n)
        ]
    ).T
    # Linear inertial regressor. A known tool and rotor are absorbed by the reference.
    base = inverse_torques(length, length, readings)
    cols = [
        (inverse_torques(length, length + delta, readings) - base).ravel()
        for delta in np.eye(n)
    ]
    cols.extend((v * delta).ravel() for delta in np.eye(n))
    coef = np.linalg.lstsq(np.stack(cols, axis=1), (tau - base).ravel(), rcond=None)[0]
    mass = length + coef[:n]
    if residual > 0.001 or np.any(mass <= 0) or np.any(kp <= 0):
        raise ValueError("unreliable fit")
    # Three bootstrapped linear models of joint increment and velocity.
    features = np.column_stack((v[:-1], (targets[1:] - q[:-1]) / 0.16))
    future = np.column_stack((np.diff(q, axis=0), v[1:]))
    rng = np.random.default_rng(81)
    models = []
    for _ in range(3):
        ids = rng.choice(len(features), int(0.88 * len(features)), replace=False)
        z = features[ids]
        models.append(
            np.linalg.solve(z.T @ z + 0.015 * np.eye(2 * n), z.T @ future[ids])
        )
    return Body(length, mass, kp, kv, coef[n:], residual, np.stack(models))


class Monitor:
    def __init__(self, body):
        self.body = body
        self.strikes = np.zeros(len(body.kp), int)
        self.disabled = np.zeros_like(self.strikes, bool)

    def update(self, before, after):
        expected = np.clip(
            (after.target - after.q) * self.body.kp - after.v * self.body.kv, -9, 9
        )
        bad = (abs(expected - after.torque) > 0.18) & (abs(after.q - before.q) < 0.0005)
        self.strikes = np.where(bad, self.strikes + 1, 0)
        self.disabled |= self.strikes >= 2
