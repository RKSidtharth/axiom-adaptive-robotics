"""Independent spatial experiment. No changes to the planar checkpoint."""

import numpy as np
import torch

from .evaluate import episode, save
from .expert import expert
from .policy import Policy
from .robot import Arm, mj
from .train import fit


def spatial(n):
    env = Arm(n, spatial=True)
    # In this dedicated experiment each moving link has gravity compensation.
    from .robot import lengths, xml

    model = xml(lengths(n), spatial=True).replace(
        "<body pos=", '<body gravcomp="1" pos='
    )
    env.m = mj.MjModel.from_xml_string(model)
    env.d = mj.MjData(env.m)
    return env


def dataset(n):
    env = spatial(n)
    data = []
    for seed in range(160):
        x, _ = env.reset(seed=seed)
        for i in range(40):
            a = expert(env)
            data.append((x, a, seed))
            x, _, done, _, _ = env.step(a)
            if done:
                break
    d = dict(zip(["x", "a", "seed"], map(np.stack, zip(*data))))
    np.savez_compressed(f"datasets/spatial_{n}.npz", **d)
    return d


if __name__ == "__main__":
    torch.manual_seed(81)
    net = fit(Policy(), [dataset(n) for n in [3, 4]], 2200, log="spatial")
    torch.save(
        dict(version=1, n=None, graph=True, state=net.state_dict()),
        "checkpoints/spatial.pt",
    )
    rows = []
    for n in (3, 4, 5):
        e = spatial(n)
        for label, c in [("BC", net), ("IK", "IK"), ("random", "random")]:
            rows.extend(
                dict(model=label, **episode(e, c, s)) for s in range(4200, 4220)
            )
    save(rows, "spatial")
