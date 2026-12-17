import csv
import json
from pathlib import Path
from statistics import mean

from .adaptive import experiment


def study():
    rows = []
    for i in range(10):
        for n in (3, 5, 7):
            seed = 8600 + i
            for group in ("healthy", "direct", "blind", "full"):
                j = 0 if group == "healthy" else 1 + i % n
                info = {}
                trial = list(experiment(n, seed, j, group, info))
                last = trial[-1]
                detected = [f["step"] for f in trial if j in f.get("failed", [])]
                errors = [
                    f["forecast_error"]
                    for f in trial
                    if f.get("forecast_error") is not None
                ]
                rows.append(
                    dict(
                        group=group,
                        n=n,
                        seed=seed,
                        joint=j,
                        result=last["result"],
                        steps=last.get("step", 0),
                        detection_delay=(min(detected) - 1 if detected else None),
                        false_alarm=any(
                            any(k != j for k in f.get("failed", [])) for f in trial
                        ),
                        forecast_mm=1000 * mean(errors) if errors else None,
                        **info,
                    )
                )
        print("completed", i + 1, flush=True)
    with open("reports/integrated.csv", "w") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for group in ["healthy", "direct", "blind", "full"]:
        r = [a for a in rows if a["group"] == group]
        stats = dict(
            count=len(r),
            success=sum(a["result"] == "Reached" for a in r),
            violations=sum(a["result"] == "Zone entered" for a in r),
            detected=sum(a["detection_delay"] is not None for a in r),
            false_alarms=sum(a["false_alarm"] for a in r),
            failed_fit=sum(a["result"] == "Calibration stopped" for a in r),
        )
        for key in [
            "forecast_mm",
            "length_mm",
            "mass_g",
            "gain_error",
            "drag_error",
            "detection_delay",
        ]:
            values = [a.get(key) for a in r if a.get(key) is not None]
            if values:
                stats[key] = mean(values)
        summary[group] = stats
    Path("reports/integrated.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    study()
