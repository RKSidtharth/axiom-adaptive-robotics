import json
from pathlib import Path

import numpy as np


def plot():
    import matplotlib.pyplot as plt

    data = json.loads(Path("reports/benchmark.json").read_text())
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.8), width_ratios=[1.5, 1], layout="constrained"
    )
    for ax, names, title in zip(
        axes,
        [["shared", "IK", "random", "flat"], ["shared", "adapt", "scratch"]],
        ["A    Reach success by joint count", "B    Ten demonstrations per new arm"],
    ):
        xs = [2, 3, 4, 5, 6] if ax == axes[0] else [5, 6]
        for i, name in enumerate(names):
            g = [v for v in data if v["n"] in xs and v["model"] == name]
            y = np.array([v["success"] for v in g]) * 100
            ax.errorbar(
                np.array(xs) + (i - (len(names) - 1) / 2) * 0.14,
                y,
                yerr=[
                    np.maximum(0, y - np.array([v["low"] for v in g]) * 100),
                    np.maximum(0, np.array([v["high"] for v in g]) * 100 - y),
                ],
                fmt="o",
                capsize=3,
                label=name,
                color=["#007f84", "#d36921", "#686393", "#434954"][i],
            )
        ax.axvspan(4.5, 6.5, color="#e7f5fa", zorder=-1)
        ax.set(
            xlim=(min(xs) - 0.5, 6.5),
            xticks=xs,
            ylim=(-2, 103),
            xlabel="Joints",
            ylabel="Success (%)",
        )
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=len(names),
            frameon=False,
            fontsize=9,
        )
    fig.suptitle(
        "AXIOM    /    Planar reaching     •     30 goals per arm, 95% Wilson intervals, held-out arms shaded",
        fontsize=12,
    )
    fig.savefig("reports/transfer.png", dpi=200)


def replay():
    from PIL import Image

    from .cell import mj, scene

    frames = json.loads(Path("reports/gantry_trace.json").read_text())
    m = mj.MjModel.from_xml_string(scene(frames[0][4]))
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.lookat[:] = [0, 0, 0.085]
    cam.elevation = -22
    cam.azimuth = 90
    cam.distance = 0.72
    images = []
    with mj.Renderer(m, 320, 480) as renderer:
        for q in frames[::2]:
            d.qpos[:] = q
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera=cam)
            images.append(Image.fromarray(renderer.render()))
    images[0].save(
        "reports/gantry.gif",
        save_all=True,
        append_images=images[1:],
        duration=120,
        loop=0,
    )


if __name__ == "__main__":
    plot()
    replay()
