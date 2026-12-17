"""Closed vocabulary vision and action interface for the simulated gantry."""

import torch

from .cell import run
from .policy import Policy
from .tasks import parse


def execute(text: str, seed: int = 100) -> dict:
    parse(text, "gantry")
    model = Policy()
    weights = torch.load("checkpoints/gantry.pt", weights_only=True)
    if weights["schema"] != "gantry-v1":
        raise ValueError("schema")
    model.load_state_dict(weights["state"])
    return run(seed, model.eval(), camera=True)[0]


if __name__ == "__main__":
    import sys

    print(execute(" ".join(sys.argv[1:])))
