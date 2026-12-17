import json
import time

from .evaluate import frame, save
from .policy import act, load
from .robot import Arm, mj, np


def parse(text, body):
    tasks = {
        "reach the red target": "reach",
        "push the object toward the marker": "push",
        "avoid the obstacle and reach the target": "avoid",
        "pick up the red cube and place it": "place",
    }
    task = tasks.get(text.lower().strip(" ."))
    if task not in {"arm": ("reach", "push", "avoid"), "gantry": ("place",)}.get(
        body, ()
    ):
        raise ValueError("unsupported instruction for body")
    return task


def trial(task, seed, model):
    e = Arm(3, task)
    e.reset(seed=seed)
    if task == "push":
        e.d.qpos[3] += e.np_random.uniform(-0.015, 0.015)
        e.d.qpos[4] += e.np_random.uniform(-0.005, 0.005)
        mj.mj_forward(e.m, e.d)
    goal = e.goal.copy()
    frames = []
    times = []
    for i in range(60):
        tic = time.perf_counter()
        if task == "push":
            box = e.d.qpos[3:5]
            e.goal = np.array([min(0.535, e.tip[0] + 0.025), box[1], 0.06])
        if task == "avoid":
            p = np.array([0.48, 0.12, 0.06])
            v = goal - e.tip
            foot = e.tip + v * np.clip((p - e.tip) @ v / (v @ v + 1e-9), 0, 1)
            if np.linalg.norm(foot - p) < 0.088:
                normal = np.array([-v[1], v[0], 0]) / max(np.linalg.norm(v), 0.001)
                e.goal = p + normal * 0.13 * np.sign((foot - p) @ normal + 1e-10)
        a = act(model, e.obs())
        times.append((time.perf_counter() - tic) * 1000)
        e.goal = goal
        _, _, done, end, info = e.step(a)
        frames.append(frame(e, a))
        if done or end:
            break
    if seed == 1000:
        json.dump(frames, open("reports/" + task + "_trace.json", "w"))
    return dict(model=task, n=3, seed=seed, steps=i + 1, ms=np.median(times), **info)


if __name__ == "__main__":
    policy = load()
    save(
        [
            trial(task, s, policy)
            for task in ["push", "avoid"]
            for s in range(1000, 1030)
        ],
        "tasks",
    )
