"""Receding-horizon control with a neural prior and online system identification."""

import numpy as np

from .discovery import chain
from .policy import act


def neural(model, b, r, prev, goal):
    points = chain(r.q, b.length)
    n = len(r.q)
    levers = points[-1] - np.vstack(([0, 0], points[:-1]))
    x = np.column_stack(
        (
            r.q / 3,
            r.v / 5,
            prev,
            3 * b.length,
            np.arange(n) / n,
            levers,
            np.zeros(n),
            np.tile([*(goal - r.tip), 0], (n, 1)),
            np.tile([0, 0, 1, 1], (n, 1)),
            b.mass,
        )
    )
    return act(model, x)


def predict(body, r, actions, disabled, goal, prev, obstacle):
    # Parallel rollouts, one model per ensemble member.
    count, h, n = actions.shape
    q = np.broadcast_to(r.q, (3, count, n)).copy()
    v = np.broadcast_to(r.v, q.shape).copy()
    paths = []
    cost = np.zeros(count)
    energy = np.zeros(count)
    limits = np.zeros(count)
    for k in range(h):
        u = actions[:, k, :]
        old_v = v
        z = np.concatenate((v, np.broadcast_to(u, q.shape)), axis=2) @ body.dynamics
        delta, v = np.split(z, 2, axis=2)
        delta[:, :, disabled] = 0
        v[:, :, disabled] = 0
        limits += np.maximum(abs(q + delta) - 2.68, 0).sum(axis=2).mean(0)
        # Estimated absolute servo work in J using mean endpoint torque.
        tau0 = np.clip(0.16 * u * body.kp - body.kv * old_v, -9, 9)
        tau1 = np.clip((0.16 * u - delta) * body.kp - body.kv * v, -9, 9)
        energy += (abs((tau0 + tau1) * 0.5 * delta)).sum(2).mean(0)
        q = np.clip(q + delta, -2.75, 2.75)
        tips = chain(q, body.length)[:, :, -1]
        paths.append(q.mean(0))
        distance = np.linalg.norm(tips - goal, axis=2)
        clearance = np.linalg.norm(tips - obstacle, axis=2)
        cost += (3 if k == h - 1 else 0.35) * distance.mean(0) + 0.7 * distance.std(0)
        cost += np.maximum(0.09 - clearance, 0).mean(0) * 15
        cost += 0.0015 * ((u - (prev if k == 0 else actions[:, k - 1])) ** 2).sum(1)
    return (
        cost + 0.004 * energy + 2 * limits,
        np.stack(paths, axis=1),
        energy,
        distance.std(0),
    )


class Search:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed + 40000)
        self.warm = None

    def plan(self, b, r, prior, disabled, goal, prev, obstacle):
        n = len(prior)
        mean = np.repeat(prior[None], 6, axis=0) if self.warm is None else self.warm
        std = 0.68
        for _ in range(2):
            noise = self.rng.standard_normal((48, 6, n))
            noise[:, 1:] = 0.6 * noise[:, :1] + 0.4 * noise[:, 1:]
            pop = np.clip(mean + noise * std, -1, 1)
            pop[0] = mean
            pop[1] = prior
            pop[2] = 0
            pop[:, :, disabled] = 0
            costs, paths, work, spread = predict(
                b, r, pop, disabled, goal, prev, obstacle
            )
            rank = costs.argsort()
            elite = pop[rank[:7]]
            mean = elite.mean(0)
            std = elite.std(0) + 0.12
        i = rank[0]
        self.warm = np.vstack((pop[i, 1:], np.zeros(n)))
        ghosts = chain(paths[rank[[0, 12, 34]], -1], b.length)
        points = chain(paths[i], b.length)[:, -1]
        return pop[i, 0], dict(
            ghosts=ghosts.tolist(),
            path=points.tolist(),
            work=float(work[i]),
            spread=float(spread[i]),
            costs=costs[rank[[0, 12, 34]]].tolist(),
            candidates=96,
        )
