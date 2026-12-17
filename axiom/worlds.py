"""Generators expose one simulation decision at a time. No wall-clock integration."""

import json
from pathlib import Path

import numpy as np
import torch

from .cell import steps
from .extensions import chassis
from .planning import Planner, dynamics
from .policy import Policy, act, load
from .robot import Arm, mj
from .shadow import Guard
from .spatial import spatial


def snapshot(m, d, cmd, status, goal=None, error=None, result=None, **more):
    if not np.isfinite(d.qpos).all():
        raise ValueError("Invalid simulated state")
    return dict(
        t=d.time,
        pose=np.column_stack((d.geom_xpos[1:], d.geom_xmat[1:])).tolist(),
        shape=[[int(k), *s] for k, s in zip(m.geom_type[1:], m.geom_size[1:])],
        command=np.asarray(cmd).tolist(),
        status=status,
        goal=None if goal is None else list(goal),
        error=None if error is None else float(error),
        result=result,
        contacts=d.ncon,
        **more,
    )


def manipulation(seed, vision):
    model = Policy()
    model.load_state_dict(
        torch.load("checkpoints/gantry.pt", weights_only=True)["state"]
    )
    phases = [
        "Align",
        "Lower",
        "Grasp",
        "Lift",
        "Transfer",
        "Lower",
        "Release",
        "Retract",
    ]
    for k, (m, d, stage, a, dest, peak) in enumerate(steps(seed, model.eval(), vision)):
        err = np.linalg.norm(d.qpos[4:7] - [dest, 0, 0.025])
        result = (
            ("Placed" if peak > 0.1 and err < 0.025 else "Missed") if k == 136 else None
        )
        yield snapshot(m, d, a, phases[stage], [dest, 0, 0.025], err, result)


def locomotion(kind, seed):
    quad = kind == "gait"
    m = chassis(quad)
    d = mj.MjData(m)
    if quad:
        amp, freq, knee, phase = json.loads(
            Path("reports/extensions.json").read_text()
        )["quad"][1]
    else:
        policy = load()
        e = Arm()
        e.reset(seed=seed)
    for i in range(100 if quad else 50):
        if quad:
            t = i * 0.02 * freq * 2 * np.pi + np.array([0, np.pi, np.pi, 0])
            d.ctrl[::2] = -0.35 + amp * np.sin(t)
            d.ctrl[1::2] = 0.7 + knee * np.sin(t + phase)
        else:
            e.d.qpos[:] = d.qpos[-3:]
            e.d.qvel[:] = d.qvel[-3:]
            mj.mj_forward(e.m, e.d)
            e.prev = act(policy, e.obs())
            d.ctrl[:4] = 2
            d.ctrl[4:] = np.clip(e.d.qpos + 0.16 * e.prev, -2.75, 2.75)
        mj.mj_step(m, d, nstep=10 if quad else 40)
        mj.mj_forward(m, d)
        goal = (
            None
            if quad
            else d.xpos[1] + d.xmat[1].reshape(3, 3) @ (e.goal + [0, 0, 0.055])
        )
        err = None if quad else np.linalg.norm(goal - d.site_xpos[0])
        end = "Finished" if i == (99 if quad else 49) else None
        if quad and (d.qpos[2] < 0.14 or abs(d.qpos[3]) < 0.75):
            end = "Fell"
        yield snapshot(
            m,
            d,
            d.ctrl,
            "Optimized gait" if quad else "Moving base",
            goal,
            err,
            end,
            travel=float(d.qpos[0]),
        )
        if end:
            break


def simulate(
    kind="space",
    n=3,
    seed=1000,
    fault="none",
    length=1.0,
    gravity=9.81,
    vision=False,
    joint=0,
):
    if kind == "adaptive":
        from .adaptive import experiment

        yield from experiment(n, seed, joint)
        return
    if kind == "place":
        yield from manipulation(seed, vision)
        return
    if kind in ["gait", "mobile"]:
        yield from locomotion(kind, seed)
        return
    if kind in ["push", "avoid", "recover"]:
        n = 3
    if kind == "space":
        e = spatial(n)
    else:
        from .robot import lengths

        e = Arm(
            n,
            task=kind if kind in ["push", "avoid"] else "reach",
            L=lengths(n) * (length if kind == "reach" else 1.0),
        )
    e.m.opt.gravity[2] = -gravity
    x, _ = e.reset(seed=seed)
    if kind == "push":
        e.d.qpos[3:5] += e.np_random.uniform([-0.015, -0.005], [0.015, 0.005])
        mj.mj_forward(e.m, e.d)
    net = load(
        "checkpoints/"
        + {"space": "projected", "push": "push"}.get(kind, "shared")
        + ".pt"
    )
    if kind == "recover":
        nets = torch.nn.ModuleList([dynamics() for _ in range(3)])
        nets.load_state_dict(torch.load("checkpoints/world.pt", weights_only=True))
        planner = Planner(net, nets)
    goal = e.goal.copy()
    guard = Guard(n)
    response = 1.0
    for k in range(60):
        status = "Policy active"
        if k >= 2 and fault != "none":
            status = fault.capitalize()
            if fault == "weak":
                e.weak = 0.24
            if fault == "friction":
                e.m.dof_frictionloss[:n] = 1.8
            if fault == "jam":
                e.m.dof_damping[0] = 500.0
            if fault == "dropout" and k == 2:
                guard.last = e.d.time - 0.2
                guard.tick(e.d.time)
                yield snapshot(
                    e.m,
                    e.d,
                    np.zeros(n),
                    "Encoder timeout",
                    goal,
                    e.distance(),
                    "Watchdog stop",
                )
                break
        if kind == "push":
            e.goal = np.array([min(0.52, e.tip[0] + 0.018), e.d.qpos[4] * 1.45, 0.06])
        elif kind == "avoid":
            p = np.array([0.48, 0.12, 0.06])
            v = goal - e.tip
            foot = e.tip + v * np.clip((p - e.tip) @ v / (v @ v + 1e-9), 0, 1)
            if np.linalg.norm(foot - p) < 0.088:
                normal = np.array([-v[1], v[0], 0]) / max(np.linalg.norm(v), 0.001)
                e.goal = p + normal * 0.13 * np.sign((foot - p) @ normal + 1e-10)
        x = e.obs()
        if kind == "space":
            from .refine import encode

            x = encode(x)
        e.goal = goal
        if kind == "recover" and response < 0.34:
            a = planner(e, x)
            status = "Low response · replanning"
        else:
            a = act(net, x)
        if fault == "jam" and k >= 2:
            a[0] = 0
        last = e.d.qpos[:n].copy()
        x, _, done, end, info = e.step(a)
        if a @ a > 0.04:
            gain = (e.d.qpos[:n] - last) @ a / (0.16 * (a @ a))
            response = 0.6 * response + 0.4 * np.clip(gain, 0, 1.2)
        result = (
            "Reached"
            if info["success"]
            else "Collision"
            if done
            else "Timeout"
            if end
            else None
        )
        yield snapshot(
            e.m,
            e.d,
            a,
            status,
            goal,
            e.distance(),
            result,
            attention=net.weights[0].tolist(),
            response=float(response),
        )
        if done or end:
            break
