import json
from pathlib import Path

from .worlds import simulate


def audit():
    rows = []
    for n in range(3, 8):
        for seed in range(7200, 7250):
            trial = list(simulate("space", n, seed))
            rows.append(
                dict(
                    n=n,
                    seed=seed,
                    error=trial[-1]["error"],
                    steps=len(trial),
                    result=trial[-1]["result"],
                )
            )
        print(n, sum(r["result"] == "Reached" for r in rows if r["n"] == n), flush=True)
    Path("reports/audit.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    audit()
