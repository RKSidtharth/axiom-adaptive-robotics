import json
import os

import numpy as np
import torch

from .policy import Policy, Single
from .robot import TRAIN


def fit(model, data, steps=1800, lr=0.002, log=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    batches = [(torch.Tensor(d["x"]), torch.Tensor(d["a"])) for d in data]
    for i in range(steps):
        x, a = batches[i % len(batches)]
        idx = torch.randint(len(x), (96,))
        pred = model(x[idx])[0]
        loss = (pred - a[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if log and (i % 100 == 0 or i == steps - 1):
            print(json.dumps(dict(run=log, step=i + 1, mse=loss.item())), flush=True)
    return model.eval()


def train(name="shared", seed=42, steps=1800):
    torch.manual_seed(seed)
    single = name == "single"
    model = Single(3) if single else Policy(name != "flat")
    data = [np.load(f"datasets/ik_v1_{n}.npz") for n in ((3,) if single else TRAIN)]
    fit(model, data, steps, log=name)
    path = f"checkpoints/{name}.pt"
    torch.save(
        dict(
            version=1,
            state=model.state_dict(),
            n=3 if single else None,
            graph=name != "flat",
            seed=seed,
            steps=steps,
        ),
        path + ".tmp",
    )
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    for name in ("shared", "flat", "single"):
        train(name)
