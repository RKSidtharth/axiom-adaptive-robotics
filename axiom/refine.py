"""Spatial observations with per-hinge geometric projections and corrective labels."""

import numpy as np
import torch

from .evaluate import episode, save
from .expert import expert
from .policy import Policy, act
from .spatial import spatial
from .train import fit


def encode(x):
    lever, err, axis = x[:, 5:8], x[:, 8:11], x[:, 11:14]
    tangent = np.cross(axis, lever)
    mag = np.linalg.norm(tangent, axis=1)
    radial = np.cross(tangent, axis)
    norm = mag + 0.015

    def dot(u, v):
        return (u * v).sum(1)

    return np.column_stack(
        (
            x[:, :5],
            mag,
            dot(err, tangent) / norm * 4,
            dot(err, radial) / norm * 4,
            dot(err, axis) * 3,
            dot(axis, lever),
            np.linalg.norm(err, axis=1),
            axis,
            x[:, 15],
            dot(err, tangent) * 6 / (0.025 + mag**2),
        )
    ).astype("f")


def collect(n, net=None):
    e = spatial(n)
    rows = []
    for seed in range(250):
        x, _ = e.reset(seed=seed + 500 * (net is not None))
        for i in range(30):
            z = encode(x)
            a = expert(e)
            rows.append((z, a))
            if e.distance() < 0.09:
                rows.extend([(z, a)] * 2)
            u = a if net is None or i % 6 == 5 else act(net, z)
            x, _, done, _, _ = e.step(u)
            if done:
                break
    return dict(zip(["x", "a"], map(np.stack, zip(*rows))))


if __name__ == "__main__":
    torch.manual_seed(83)
    data = [collect(n) for n in [3, 4]]
    net = fit(Policy(), data, 1600, log="first")
    data += [collect(n, net) for n in [3, 4]]
    fit(net, data, 1400, 0.0007, log="corrections")
    torch.save(
        dict(
            version=1,
            n=None,
            graph=True,
            state=net.state_dict(),
            encoder="projected-v1",
        ),
        "checkpoints/projected.pt",
    )
    rows = []
    for n in (3, 4, 5):
        e = spatial(n)
        for label, c in [
            ("Projected BC", lambda e, x: act(net, encode(x))),
            ("IK", "IK"),
        ]:
            rows.extend(
                dict(model=label, **episode(e, c, s)) for s in range(6100, 6130)
            )
    save(rows, "projected")
