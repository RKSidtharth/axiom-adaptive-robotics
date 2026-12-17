"""Expert-free PPO. Gaussian raw actions passed through a fixed clipping wrapper."""

import numpy as np
import torch as t

from .evaluate import evaluate, save
from .policy import Policy
from .robot import Arm


def run(updates=30, seed=7, resume=False):
    t.manual_seed(seed)
    net = Policy()
    sigma = t.nn.Parameter(t.tensor(-0.8))
    params = [*net.parameters(), sigma]
    opt = t.optim.Adam(params, lr=0.0008)
    start = 0
    path = "checkpoints/ppo.pt"
    if resume:
        ck = t.load(path, weights_only=True)
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        sigma.data.copy_(ck["sigma"])
        start = ck["steps"]
        t.set_rng_state(ck["rng"])
    for u in range(start, start + updates):
        n = 2 + u % 3
        envs = [Arm(n) for _ in range(8)]
        obs = t.Tensor(
            np.stack([e.reset(seed=seed + 8 * u + i)[0] for i, e in enumerate(envs)])
        )
        buf = []
        with t.no_grad():
            for k in range(32):
                mu, v = net(obs)
                dist = t.distributions.Normal(mu, sigma.exp())
                a = dist.sample()
                outcomes = [e.step(cmd) for e, cmd in zip(envs, a.clamp(-1, 1).numpy())]
                x, r, done, _, _ = zip(*outcomes)
                buf.append(
                    (
                        obs,
                        a,
                        dist.log_prob(a).sum(-1),
                        v,
                        t.Tensor(r),
                        1 - t.Tensor(done),
                    )
                )
                obs = t.Tensor(
                    np.stack(
                        [e.reset()[0] if d else y for e, d, y in zip(envs, done, x)]
                    )
                )
            nv = net(obs)[1]
            adv = []
            g = 0
            for _, _, _, v, r, m in reversed(buf):
                g = r + 0.99 * m * nv - v + 0.94 * m * g
                adv.append(g)
                nv = v
        x, a, old, v, reward, _ = [t.cat(z) for z in zip(*buf)]
        gae = t.cat(adv[::-1])
        ret = v + gae
        gae = (gae - gae.mean()) / (gae.std() + 1e-6)
        opt.param_groups[0]["lr"] = 0.0008 / (1 + u / 50)
        for epoch in range(4):
            for idx in t.randperm(len(x)).split(64):
                mu, val = net(x[idx])
                dist = t.distributions.Normal(mu, sigma.exp())
                ratio = (dist.log_prob(a[idx]).sum(-1) - old[idx]).exp()
                loss = (
                    -t.minimum(
                        ratio * gae[idx], ratio.clamp(0.8, 1.2) * gae[idx]
                    ).mean()
                    + 0.5 * (val - ret[idx]).square().mean()
                    - 0.003 * dist.entropy().mean()
                )
                opt.zero_grad()
                loss.backward()
                t.nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()
        print(u, n, reward.mean().item(), loss.item(), flush=True)
        t.save(
            dict(
                version=1,
                n=None,
                graph=True,
                state=net.state_dict(),
                steps=u + 1,
                opt=opt.state_dict(),
                rng=t.get_rng_state(),
                sigma=sigma.detach(),
                seed=seed,
            ),
            path,
        )
    save(
        [
            dict(model="PPO", **r)
            for n in (2, 3, 4)
            for r in evaluate(Arm(n), net.eval())
        ],
        "ppo",
    )


if __name__ == "__main__":
    run()
