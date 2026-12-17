import json
from pathlib import Path

from .worlds import simulate


def run():
    out = []
    for seed in range(5100, 5120):
        for kind in ("reach", "recover"):
            for fault in ("none", "weak", "friction", "jam"):
                rows = list(simulate(kind, 3, seed, fault))
                out.append(
                    dict(
                        seed=seed,
                        kind=kind,
                        fault=fault,
                        replans=sum("replanning" in row["status"] for row in rows),
                        error=rows[-1]["error"],
                        result=rows[-1]["result"],
                    )
                )
    Path("reports/faults.json").write_text(json.dumps(out, indent=2))
    for kind in ("reach", "recover"):
        for fault in ("none", "weak", "friction", "jam"):
            g = [r for r in out if r["kind"] == kind and r["fault"] == fault]
            print(
                kind,
                fault,
                sum(r["result"] == "Reached" for r in g),
                sum(r["replans"] for r in g),
            )


if __name__ == "__main__":
    run()
