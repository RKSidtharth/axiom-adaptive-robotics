"""Paired run seeds. Novel link lengths and equal sampling budgets."""

from .evaluate import evaluate, save
from .expert import collect
from .policy import Policy, torch
from .robot import TEST, TRAIN, Arm, lengths, np
from .train import fit


def run():
    rows = []
    normal = [np.load(f"datasets/ik_v1_{n}.npz") for n in TRAIN]
    varied = [collect(n, 180, 0, True) for n in TRAIN]
    for seed in (14, 25, 36):
        for label, data in [("fixed", normal), ("varied", varied)]:
            torch.manual_seed(seed)
            model = fit(Policy(), data, 900)
            for n in TEST:
                env = Arm(
                    n, L=lengths(n) * np.linspace(1.25, 0.73, n), payload=0.3, weak=0.62
                )
                rows.extend(
                    dict(model=label, run=seed, **r) for r in evaluate(env, model, 20)
                )
            print(seed, label, flush=True)
    save(rows, "replication")


if __name__ == "__main__":
    run()
