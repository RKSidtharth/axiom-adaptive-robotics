import argparse
import json
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description="AXIOM | run from repository root")
    p.add_argument(
        "command",
        choices="doctor simulate inspect train evaluate transfer benchmark dashboard replay shadow".split(),
    )
    p.add_argument(
        "--robot", type=int, choices=range(2, 8), default=3, help="hinge count"
    )
    p.add_argument("--file", type=Path)
    p.add_argument("--checkpoint", default="checkpoints/shared.pt")
    p.add_argument(
        "--config", choices=["shared", "single", "flat", "ppo"], default="shared"
    )
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--resume", action="store_true", help="PPO only")
    a = p.parse_args()
    cmd = a.command
    if cmd == "doctor":
        subprocess.run(["bash", "doctor.sh"])
        import gymnasium
        import mujoco
        import torch

        print(
            torch.__version__,
            mujoco.__version__,
            gymnasium.__version__,
            "CUDA available",
            torch.cuda.is_available(),
        )
        return
    from .evaluate import benchmark, episode, evaluate
    from .policy import load
    from .robot import Arm, graph

    if cmd == "dashboard":
        import uvicorn

        uvicorn.run("axiom.api:app", host="127.0.0.1", port=8080)
    elif cmd == "inspect":
        from .parse import read

        print(json.dumps(read(a.file) if a.file else graph(Arm(a.robot).m), indent=2))
    elif cmd == "train":
        if a.config == "ppo":
            from .ppo import run

            run(resume=a.resume)
        else:
            from .train import train

            train(a.config)
    elif cmd == "benchmark":
        benchmark()
    elif cmd == "simulate":
        print(episode(Arm(a.robot), load(a.checkpoint), a.seed, True))
    elif cmd == "shadow":
        from .shadow import mock

        print(mock())
    elif cmd == "replay":
        import matplotlib.pyplot as plt

        data = json.loads(Path(f"reports/episode_{a.robot}.json").read_text())
        for d in data:
            plt.cla()
            plt.axis([-0.7, 0.7, -0.7, 0.7])
            plt.gca().set_aspect("equal")
            plt.plot(*list(zip(*d["points"]))[:2], "o-")
            plt.scatter(*d["goal"][:2], marker="x")
            plt.title(f"Recorded • {d['time']:.2f} s")
            plt.pause(0.08)
        plt.show()
    else:
        rows = evaluate(Arm(a.robot), load(a.checkpoint))
        print(sum(r["success"] for r in rows), "of", len(rows))


if __name__ == "__main__":
    main()
