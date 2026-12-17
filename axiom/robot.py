import gymnasium as gym
import mujoco as mj
import numpy as np

TRAIN = (2, 3, 4)
TEST = (5, 6)


def lengths(n):
    if n not in range(2, 8):
        raise ValueError("2–7 hinges required")
    return np.linspace(0.87, 1.13, n) * 0.65 / n


def xml(L, task="reach", payload=0, spatial=False):
    if (
        not 2 <= len(L) <= 7
        or not all(0.04 < x < 0.5 for x in L)
        or not 0 <= payload <= 2
    ):
        raise ValueError("geometry or load")
    s = '<mujoco><compiler angle="radian"/><option timestep=".002" integrator="implicitfast"/><worldbody><geom type="plane" size="2 2 .1"/>'
    motors = ""
    for i, link_len in enumerate(L):
        pos = (
            "0 0 .55"
            if spatial and not i
            else ("0 0 .06" if not i else f"{L[i - 1]} 0 0")
        )
        axis = "0 1 0" if spatial and i % 2 else "0 0 1"
        s += f'<body pos="{pos}"><joint name="j{i}" axis="{axis}" range="-2.8 2.8" damping=".35" armature=".012"/><geom type="capsule" fromto="0 0 0 {link_len} 0 0" size=".012" mass="{link_len}" contype="0" conaffinity="0"/>'
        motors += f'<position joint="j{i}" kp="40" kv="3" forcerange="-9 9" ctrlrange="-2.8 2.8"/>'
    s += (
        f'<site pos="{link_len} 0 0"/><geom type="sphere" pos="{link_len} 0 0" size=".023" mass="{0.04 + payload}"/>'
        + "</body>" * len(L)
    )
    if task == "push":
        s += '<body pos=".4 0 .04"><freejoint/><geom type="box" size=".034 .034 .04" mass=".08" friction=".25 .01 .001"/></body>'
    if task == "avoid":
        s += '<geom type="cylinder" size=".045 .1" pos=".48 .12 .1"/>'
    return s + "</worldbody><actuator>" + motors + "</actuator></mujoco>"


def graph(m):
    nodes = []
    for i, b in enumerate(m.jnt_bodyid):
        if m.jnt_type[i] != mj.mjtJoint.mjJNT_HINGE:
            raise ValueError("hinge chains only")
        p = int(m.body_parentid[b])
        if p != i or b != i + 1:
            raise ValueError("serial chain required")
        nodes.append(
            dict(
                id=i,
                parent=i - 1,
                axis=m.jnt_axis[i].tolist(),
                limits=m.jnt_range[i].tolist() if m.jnt_limited[i] else None,
                mass=float(m.body_mass[b]),
                inertia=m.body_inertia[b].tolist(),
                offset=m.body_pos[b].tolist(),
                effort=m.actuator_forcerange[i].tolist()
                if i < m.nu and m.actuator_forcelimited[i]
                else None,
            )
        )
    if not nodes:
        raise ValueError("no hinges")
    return nodes


class Arm(gym.Env):
    def __init__(self, n=3, task="reach", payload=0, weak=1, spatial=False, L=None):
        self.n = n
        self.L = lengths(n) if L is None else np.asarray(L)
        if (
            len(self.L) != n
            or task not in ("reach", "push", "avoid")
            or not 0 < weak <= 1
        ):
            raise ValueError("configuration")
        self.m = mj.MjModel.from_xml_string(xml(self.L, task, payload, spatial))
        self.d = mj.MjData(self.m)
        self.task, self.weak = task, weak
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n, 16), np.float32)

    @property
    def tip(self):
        return self.d.site_xpos[0]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        d, n = self.d, self.n
        mj.mj_resetData(self.m, d)
        d.qpos[:n] = self.np_random.uniform(-1.25, 1.25, n)
        mj.mj_forward(self.m, d)
        self.goal = self.tip.copy()
        d.qpos[:n] = self.np_random.uniform(-0.9, 0.9, n)
        if self.task == "push":
            d.qpos[:n] = 0
            b, c = self.L[0], self.L[1:].sum()
            if not abs(b - c) < 0.325 < b + c:
                raise ValueError("push requires compatible lengths")
            angle = np.arccos((0.325**2 - b * b - c * c) / (2 * b * c))
            d.qpos[:2] = [-np.arctan2(c * np.sin(angle), b + c * np.cos(angle)), angle]
            self.goal = np.array([0.54, 0, 0.06])
        d.ctrl[:] = d.qpos[:n]
        self.prev = np.zeros(n)
        self.t = 0
        mj.mj_forward(self.m, d)
        return self.obs(), {}

    def obs(self):
        n, d = self.n, self.d
        q = d.qpos[:n]
        v = self.tip - d.xanchor[:n]
        e = self.goal - self.tip
        return np.column_stack(
            [
                q / 3,
                d.qvel[:n] / 5,
                self.prev,
                self.L * 3,
                np.arange(n) / n,
                v,
                np.tile(e, (n, 1)),
                d.xaxis[:n],
                np.ones(n),
                self.m.body_mass[1 : n + 1],
            ]
        ).astype("f")

    def distance(self):
        if self.task == "push":
            return np.linalg.norm(self.d.qpos[self.n : self.n + 2] - self.goal[:2])
        return np.linalg.norm(self.tip - self.goal)

    def step(self, a):
        a = np.asarray(a)
        if a.shape != (self.n,) or not np.isfinite(a).all() or abs(a).max() > 1:
            raise ValueError("invalid command")
        old = self.distance()
        d = self.d
        d.ctrl[:] = np.clip(d.qpos[: self.n] + 0.16 * a * self.weak, -2.75, 2.75)
        mj.mj_step(self.m, d, nstep=40)
        mj.mj_forward(self.m, d)
        self.t += 1
        dist = self.distance()
        collision = self.task == "avoid" and d.ncon > 0
        ok = bool(dist < 0.035 and not collision)
        r = (
            10 * (old - dist)
            - 0.002 * np.mean((a - self.prev) ** 2)
            + ok
            - 2 * collision
        )
        self.prev = a.copy()
        return (
            self.obs(),
            float(r),
            ok or collision,
            self.t >= 60,
            dict(success=ok, error=float(dist), collision=collision),
        )
