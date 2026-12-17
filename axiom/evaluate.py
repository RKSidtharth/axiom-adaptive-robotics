import copy
import csv
import json
import time

import numpy as np
import torch

from .expert import collect, expert
from .policy import Policy, act, load
from .robot import TEST, TRAIN, Arm
from .train import fit


def episode(env, controller, seed, record=False):
    x, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    frames = []
    elapsed = []
    for t in range(60):
        tic = time.perf_counter_ns()
        if controller == "IK":
            a = expert(env)
        elif controller == "random":
            a = rng.uniform(-1, 1, env.n)
        elif isinstance(controller, torch.nn.Module):
            a = act(controller, x)
        else:
            a = controller(env, x)
        elapsed.append((time.perf_counter_ns() - tic) / 1e6)
        x, r, done, end, info = env.step(a)
        if record:
            frames.append(frame(env, a))
        if done or end:
            break
    if record:
        with open(f"reports/episode_{env.n}.json", "w") as f:
            json.dump(frames, f)
    return dict(seed=seed, n=env.n, steps=t + 1, ms=float(np.median(elapsed)), **info)


def frame(e, a):
    return dict(
        points=np.vstack([e.d.xanchor[: e.n], e.tip]).tolist(),
        q=e.d.qpos.tolist(),
        goal=e.goal.tolist(),
        action=a.tolist(),
        time=e.d.time,
        error=float(e.distance()),
    )


def evaluate(env, c, count=30, record=False):
    return [episode(env, c, s, record and s == 1000) for s in range(1000, 1000 + count)]


def save(rows, name):
    with open("reports/" + name + ".csv", "w") as f:
        out = csv.DictWriter(f, rows[0])
        out.writeheader()
        out.writerows(rows)
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["n"]), []).append(r)
    results = []
    for (label, n), g in groups.items():
        k = len(g)
        p = sum(r["success"] for r in g) / k
        center = (p + 1.92 / k) / (1 + 3.84 / k)
        radius = 1.96 * np.sqrt(p * (1 - p) / k + 0.96 / k**2) / (1 + 3.84 / k)
        results.append(
            dict(
                model=label,
                n=n,
                trials=k,
                success=p,
                low=max(0, center - radius),
                high=min(1, center + radius),
                mm=np.mean([r["error"] for r in g]) * 1000,
                ms=np.median([r["ms"] for r in g]),
            )
        )
        print(label, n, round(p, 3), flush=True)
    with open("reports/" + name + ".json", "w") as f:
        json.dump(results, f, indent=2)


def benchmark():
    rows = []
    model = load()
    for n in TRAIN + TEST:
        env = Arm(n)
        cases = {
            "shared": model,
            "IK": "IK",
            "random": "random",
            "flat": load("checkpoints/flat.pt"),
        }
        if n == 3:
            cases["single"] = load("checkpoints/single.pt")
        if n in TEST:
            data = collect(n, 10, 500)
            for name in ["adapt", "scratch"]:
                torch.manual_seed(12)
                net = copy.deepcopy(model) if name == "adapt" else Policy()
                torch.manual_seed(13)
                cases[name] = fit(net, [data], 120, 0.0008)
        for name, c in cases.items():
            rows.extend(
                dict(model=name, **r) for r in evaluate(env, c, record=name == "shared")
            )
    save(rows, "benchmark")


if __name__ == "__main__":
    benchmark()
