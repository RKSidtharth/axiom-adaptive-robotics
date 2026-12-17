import numpy as np

from .robot import TRAIN, Arm


def expert(env):
    d, n = env.d, env.n
    j = np.cross(d.xaxis[:n], env.tip - d.xanchor[:n]).T
    v = j.T @ np.linalg.solve(j @ j.T + 0.012 * np.eye(3), env.goal - env.tip)
    return v / max(0.17, abs(v).max())


def collect(n, count=180, start=0, randomize=False):
    env = Arm(n)
    rows = []
    for seed in range(start, start + count):
        if randomize:
            rng = np.random.default_rng(seed)
            env = Arm(
                n,
                L=env.L * 0
                + np.linspace(0.87, 1.13, n) * 0.65 / n * rng.uniform(0.8, 1.2, n),
                payload=rng.uniform(0, 0.2),
                weak=rng.uniform(0.7, 1),
            )
        x, _ = env.reset(seed=seed)
        for t in range(40):
            a = expert(env)
            y, r, done, _, info = env.step(a)
            rows.append((x, a, y, seed, t, info["success"]))
            x = y
            if done:
                break
    return {
        k: np.array(v)
        for k, v in zip(("x", "a", "y", "seed", "t", "success"), zip(*rows))
    }


if __name__ == "__main__":
    for n in TRAIN:
        data = collect(n)
        print(n, len(data["x"]), sum(data["success"]), flush=True)
        np.savez_compressed(f"datasets/ik_v1_{n}.npz", **data)
