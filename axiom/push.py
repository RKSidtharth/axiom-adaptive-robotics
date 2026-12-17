import json
import time

import torch

from .evaluate import frame, save
from .expert import expert
from .policy import act, load
from .robot import Arm, mj, np
from .train import fit


def rollout(seed, model=None):
    e = Arm(3, "push")
    e.reset(seed=seed)
    e.d.qpos[3:5] += e.np_random.uniform([-0.015, -0.005], [0.015, 0.005])
    mj.mj_forward(e.m, e.d)
    dest = e.goal.copy()
    rows = []
    frames = []
    times = []
    for i in range(60):
        start = time.perf_counter()
        box = e.d.qpos[3:5]
        e.goal = np.array([min(0.52, e.tip[0] + 0.018), box[1] * 1.45, 0.06])
        x = e.obs()
        a = expert(e) if model is None else act(model, x)
        times.append((time.perf_counter() - start) * 1000)
        rows.append((x, a))
        e.goal = dest
        _, _, done, end, info = e.step(a)
        frames.append(frame(e, a))
        if done or end:
            break
    return (
        dict(
            model="push BC" if model else "push IK",
            n=3,
            seed=seed,
            ms=np.median(times),
            steps=i + 1,
            **info,
        ),
        rows,
        frames,
    )


if __name__ == "__main__":
    torch.manual_seed(8)
    x, a = map(np.stack, zip(*(r for seed in range(40) for r in rollout(seed)[1])))
    np.savez_compressed("datasets/push_v1.npz", x=x, a=a)
    net = fit(load(), [dict(x=x, a=a), np.load("datasets/ik_v1_3.npz")], 750, 0.0008)
    torch.save(
        dict(version=1, n=None, graph=True, state=net.state_dict()),
        "checkpoints/push.pt",
    )
    results = []
    for model in [net, None]:
        for seed in range(2000, 2030):
            row, _, frames = rollout(seed, model)
            results.append(row)
            if model and seed == 2000:
                json.dump(frames, open("reports/push_bc_trace.json", "w"))
    save(results, "push")
