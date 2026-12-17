"""Independent SAC and deterministic transformer action chunks."""

import copy

import numpy as np
import torch
from torch import nn

from .evaluate import evaluate, save
from .policy import Policy
from .robot import TRAIN, Arm


def mlp(i, o):
    return nn.Sequential(
        nn.Linear(i, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, o)
    )


class Gaussian(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = mlp(48, 6)

    def forward(self, x, sample=False):
        mean, scale = self.actor(x.flatten(1)).chunk(2, -1)
        if not sample:
            return mean.tanh(), None
        dist = torch.distributions.Normal(mean, scale.clamp(-4, 1).exp())
        z = dist.rsample()
        a = z.tanh()
        return a, (dist.log_prob(z) - torch.log(1 - a.square() + 1e-6)).sum(-1)


def sac(steps=3000):
    torch.manual_seed(20)
    rng = np.random.default_rng(20)
    net = Gaussian()
    q = nn.ModuleList([mlp(51, 1), mlp(51, 1)])
    target = copy.deepcopy(q)
    actor = torch.optim.Adam(net.parameters(), 0.0005)
    critic = torch.optim.Adam(q.parameters(), 0.0005)

    def values(models, x, a):
        return torch.cat([m(torch.cat([x.flatten(1), a], 1)) for m in models], 1)

    e = Arm(3)
    x = e.reset(seed=20)[0]
    replay = []
    for k in range(steps):
        with torch.no_grad():
            a = (
                rng.uniform(-1, 1, 3)
                if k < 256
                else net(torch.Tensor(x[None]), True)[0][0].numpy()
            )
        y, r, d, end, _ = e.step(a)
        replay.append((x, a, r, y, 1.0 - d))
        x = e.reset()[0] if d or end else y
        if k < 256:
            continue
        s, u, reward, nxt, mask = [
            torch.Tensor(np.asarray(z))
            for z in zip(*(replay[j] for j in rng.integers(k + 1, size=96)))
        ]
        with torch.no_grad():
            action, lp = net(nxt, True)
            backup = reward + 0.99 * mask * (
                values(target, nxt, action).amin(1) - 0.08 * lp
            )
        loss = (values(q, s, u) - backup[:, None]).square().mean()
        critic.zero_grad()
        loss.backward()
        critic.step()
        action, lp = net(s, True)
        loss = (0.08 * lp - values(q, s, action).amin(1)).mean()
        actor.zero_grad()
        loss.backward()
        actor.step()
        with torch.no_grad():
            for slow, fast in zip(target.parameters(), q.parameters()):
                slow.lerp_(fast, 0.005)
    torch.save(net.state_dict(), "checkpoints/sac3.pt")
    return net


class Chunks(Policy):
    def __init__(self):
        super().__init__()
        self.actor[-2] = nn.Linear(32, 3)

    def forward(self, x):
        # Broadcast the actuator mask over the three predicted actions.
        h = self.token(x)
        ids = torch.arange(x.size(1))
        dist = (ids[:, None] - ids).abs()
        h = h + self.msg((dist == 1).float() @ h)
        bias = self.bias(dist).permute(2, 0, 1).repeat(len(x), 1, 1)
        z, _ = self.att(h, h, h, attn_mask=bias)
        h = self.norm(h + z)
        h = h + self.ff(h)
        chunk = self.actor(torch.cat([h, h.mean(1, keepdim=True).expand_as(h)], -1))
        return chunk[:, :, 0], chunk


def chunks():
    torch.manual_seed(23)
    net = Chunks()
    opt = torch.optim.Adam(net.parameters(), 0.002)
    batches = []
    for n in TRAIN:
        d = np.load(f"datasets/ik_v1_{n}.npz")
        i = np.flatnonzero(d["seed"][2:] == d["seed"][:-2])
        batches.append(
            (
                torch.Tensor(d["x"][i]),
                torch.Tensor(np.stack([d["a"][i + j] for j in range(3)], -1)),
            )
        )
    for k in range(900):
        x, a = batches[k % 3]
        idx = torch.randint(len(x), (96,))
        loss = (net(x[idx])[1] - a[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(net.state_dict(), "checkpoints/chunk.pt")
    return net.eval()


if __name__ == "__main__":
    rows = [dict(model="SAC", **r) for r in evaluate(Arm(), sac())]
    net = chunks()
    rows.extend(dict(model="chunk", **r) for n in TRAIN for r in evaluate(Arm(n), net))
    save(rows, "baselines")
