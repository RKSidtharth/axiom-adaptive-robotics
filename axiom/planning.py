import numpy as np
import torch as t
from torch import nn

from .evaluate import evaluate, save
from .policy import act, load
from .robot import Arm


def dynamics():
    return nn.Sequential(
        nn.Linear(51, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 3)
    )


def learn():
    data = np.load("datasets/ik_v1_3.npz")
    x = t.Tensor(np.column_stack([data["x"].reshape(-1, 48), data["a"]]))
    y = t.Tensor((data["x"][:, 0, 8:11] - data["y"][:, 0, 8:11]) * 20)
    t.manual_seed(9)
    nets = nn.ModuleList([dynamics() for _ in range(3)])
    for net in nets:
        opt = t.optim.Adam(net.parameters(), 0.003)
        for _ in range(800):
            i = t.randint(len(x), (128,))
            loss = (net(x[i]) - y[i]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    t.save(nets.state_dict(), "checkpoints/world.pt")
    return nets


class Planner:
    def __init__(self, policy, nets):
        self.policy, self.nets = policy, nets

    @t.no_grad()
    def __call__(self, e, x):
        a = act(self.policy, x)
        actions = np.vstack(
            [a, a * 0.6, a * 1.4, a + np.eye(3) * 0.25, a - np.eye(3) * 0.25]
        ).clip(-1, 1)
        z = t.Tensor(np.column_stack([np.tile(x.ravel(), (len(actions), 1)), actions]))
        pred = np.stack([m(z).numpy() / 20 for m in self.nets])
        delta = pred.mean(0)
        risk = np.linalg.norm(pred.std(0), axis=1)
        score = (
            np.linalg.norm(x[0, 8:11] - delta, axis=1)
            + 0.5 * risk
            + 0.001 * np.linalg.norm(actions - e.prev, axis=1)
            + 0.0005 * np.sum(actions**2, 1)
        )
        self.preview = dict(
            actions=actions.tolist(),
            delta=delta.tolist(),
            spread=risk.tolist(),
            cost=score.tolist(),
        )
        return actions[score.argmin()]


class Adaptive:
    def __init__(self, policy):
        self.policy = policy

    def __call__(self, e, x):
        if not e.t:
            self.gain = 0.58
        elif np.linalg.norm(e.prev) > 0.2:
            response = (
                (e.d.qpos[: e.n] - self.last) @ e.prev / (0.16 * (e.prev @ e.prev))
            )
            self.gain = 0.7 * self.gain + 0.3 * np.clip(response, 0.08, 1.2)
        self.last = e.d.qpos[: e.n].copy()
        self.fault = self.gain < 0.35
        return np.clip(act(self.policy, x) * np.clip(0.58 / self.gain, 0.7, 2.5), -1, 1)


if __name__ == "__main__":
    policy = load()
    planner = Planner(policy, learn())
    rows = []
    for case, env in [
        ("nominal", Arm()),
        ("payload", Arm(payload=0.8)),
        ("weak", Arm(weak=0.24)),
    ]:
        for name, c in [
            ("direct", policy),
            ("adaptive", Adaptive(policy)),
            ("plan", planner),
        ]:
            rows.extend(dict(model=case + " " + name, **r) for r in evaluate(env, c))
    save(rows, "planning")
