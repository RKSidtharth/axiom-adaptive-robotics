"""Optional simulation probes, independent of the reaching benchmark."""

import copy
import json

import numpy as np
import torch

from .evaluate import evaluate
from .expert import collect
from .policy import act, load
from .robot import Arm, lengths, mj, xml
from .train import fit


def chassis(quad):
    parts = ""
    motors = ""
    for i, (x, y) in enumerate(((x, y) for x in [-0.16, 0.16] for y in [-0.12, 0.12])):
        if quad:
            parts += f'<body pos="{x} {y} 0"><joint name="a{i}" axis="0 1 0" damping=".4" range="-.9 .9"/><geom type="capsule" size=".02" fromto="0 0 0 0 0 -.13"/><body pos="0 0 -.13"><joint name="b{i}" axis="0 1 0" damping=".4" range="0 1.6"/><geom type="capsule" size=".023" fromto="0 0 0 0 0 -.13"/></body></body>'
            motors += "".join(
                f'<position joint="{j}{i}" kp="45" kv="1.5" forcerange="-6 6"/>'
                for j in "ab"
            )
        else:
            parts += f'<body pos="{x} {y} -.04"><joint name="w{i}" axis="0 1 0" damping=".02"/><geom type="cylinder" size=".067 .018" euler="1.570796 0 0"/></body>'
            motors += f'<velocity joint="w{i}" kv="2" forcerange="-3 3"/>'
    if not quad:
        arm = xml(lengths(3))
        parts += (
            '<body pos="0 0 .055">'
            + arm[arm.index("<body") : arm.index("</worldbody>")]
            + "</body>"
        )
        motors += arm.split("<actuator>")[1].split("</actuator>")[0]
    h = 0.28 if quad else 0.11
    return mj.MjModel.from_xml_string(
        f'<mujoco><compiler angle="radian"/><option integrator="implicitfast"/><worldbody><geom type="plane" size="3 3 .1"/><body pos="0 0 {h}"><freejoint/><geom type="box" size=".19 .09 .04" mass="3"/>{parts}</body></worldbody><actuator>{motors}</actuator></mujoco>'
    )


def gait(m, params):
    d = mj.MjData(m)
    amp, freq, knee, phase = params
    for k in range(100):
        t = k * 0.02 * freq * 2 * np.pi + np.array([0, np.pi, np.pi, 0])
        d.ctrl[::2] = -0.35 + amp * np.sin(t)
        d.ctrl[1::2] = 0.7 + knee * np.sin(t + phase)
        mj.mj_step(m, d, nstep=10)
        if d.qpos[2] < 0.14 or abs(d.qpos[3]) < 0.75:
            return -1.0
    return float(d.qpos[0] - 0.5 * abs(d.qpos[1]))


def search():
    m = chassis(True)
    rng = np.random.default_rng(0)
    mu = np.array([0.25, 1.6, 0.28, 1.5])
    std = np.array([0.15, 0.6, 0.15, 1.4])
    best = (-2, None)
    for _ in range(5):
        pop = np.clip(rng.normal(mu, std, (16, 4)), [0, 0.6, 0, -3], [0.5, 3, 0.65, 3])
        scores = np.array([gait(m, a) for a in pop])
        top = pop[scores.argsort()[-4:]]
        mu, std = top.mean(0), top.std(0) + 0.01
        if scores.max() > best[0]:
            best = float(scores.max()), pop[scores.argmax()].tolist()
    return best


def mobile():
    m = chassis(False)
    d = mj.MjData(m)
    policy = load()
    env = Arm()
    env.reset(seed=1234)
    for i in range(50):
        env.d.qpos[:] = d.qpos[-3:]
        env.d.qvel[:] = d.qvel[-3:]
        mj.mj_forward(env.m, env.d)
        env.prev = act(policy, env.obs())
        d.ctrl[:4] = 2
        d.ctrl[4:] = np.clip(env.d.qpos + 0.16 * env.prev, -2.75, 2.75)
        mj.mj_step(m, d, nstep=40)
    return dict(base_x=float(d.qpos[0]), local_error=float(env.distance()))


def replay_update():
    torch.manual_seed(16)
    old = load()
    data = [np.load(f"datasets/ik_v1_{n}.npz") for n in (2, 3, 4)]
    candidate = fit(copy.deepcopy(old), data + [collect(7, 12, 600)], 160, 0.0003)

    def score(net):
        return [
            sum(r["success"] for r in evaluate(Arm(n), net, 12)) for n in (2, 3, 4, 7)
        ]

    before, after = score(old), score(candidate)
    passed = all(a >= b for a, b in zip(after, before)) and after[-1] > before[-1]
    if passed:
        torch.save(
            dict(version=1, state=candidate.state_dict(), graph=True, n=None),
            "checkpoints/candidate.pt",
        )
    return dict(before=before, after=after, accepted=passed)


if __name__ == "__main__":
    result = dict(quad=search(), mobile=mobile(), replay=replay_update())
    print(result)
    json.dump(result, open("reports/extensions.json", "w"))
