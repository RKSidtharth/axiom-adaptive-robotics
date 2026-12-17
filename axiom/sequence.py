"""Three-step recurrent displacement forecast conditioned on planned actions."""

import json

import numpy as np
import torch
from torch import nn

from .policy import act, load
from .robot import Arm


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.init = nn.Linear(48, 48)
        self.gru = nn.GRU(3, 48, batch_first=True)
        self.head = nn.Linear(48, 3)

    def forward(self, x, a):
        h = self.init(x.flatten(1)).tanh()[None]
        z, _ = self.gru(a, h)
        return self.head(z).cumsum(1)


def windows(x, a, y, ids):
    idx = np.flatnonzero(ids[2:] == ids[:-2])
    steps = idx[:, None] + np.arange(3)
    return [
        torch.Tensor(v)
        for v in (x[idx], a[steps], (x[idx, None, 0, 8:11] - y[steps, 0, 8:11]) * 20)
    ]


def run():
    torch.manual_seed(55)
    d = np.load("datasets/ik_v1_3.npz")
    x, a, y = windows(d["x"], d["a"], d["y"], d["seed"])
    net = Forecast()
    opt = torch.optim.Adam(net.parameters(), 0.002)
    for i in range(700):
        idx = torch.randint(len(x), (64,))
        loss = (net(x[idx], a[idx]) - y[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(net.state_dict(), "checkpoints/sequence.pt")
    policy = load()
    env = Arm()
    rows = []
    for seed in range(3000, 3030):
        obs, _ = env.reset(seed=seed)
        for _ in range(60):
            u = act(policy, obs)
            nxt, _, done, end, _ = env.step(u)
            rows.append((obs, u, nxt, seed))
            obs = nxt
            if done or end:
                break
    x, a, y = windows(*map(np.asarray, zip(*rows)))

    def mm(err):
        return (err.norm(dim=-1).mean(0) * 50).tolist()

    out = dict(windows=len(x), stationary=mm(y), gru=mm(y - net(x, a).detach()))
    json.dump(out, open("reports/forecast.json", "w"))
    print(out)


if __name__ == "__main__":
    run()
