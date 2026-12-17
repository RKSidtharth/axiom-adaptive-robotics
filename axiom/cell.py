"""Separate tabletop gantry. Friction grasps only, no welds."""

from .robot import mj, np


def scene(x):
    fingers = "".join(
        f'<body pos="0 {s * 0.063} 0"><joint type="slide" axis="0 {-s} 0" range="0 .043" damping="3"/><geom type="box" size=".024 .007 .03" mass=".04" friction="2 .01 .001"/></body>'
        for s in (-1, 1)
    )
    motors = "".join(f'<position joint="{i}" kp="800" kv="26"/>' for i in ["x", "z"])
    return f"""<mujoco><option integrator="implicitfast" timestep=".001" cone="elliptic"/>
    <worldbody><light pos="0 0 1"/><camera name="top" pos="0 0 .7" fovy="55"/>
    <geom type="plane" size="1 1 .1"/>
    <body pos="0 0 0" gravcomp="1"><joint name="x" type="slide" axis="1 0 0" range="-.32 .32"/>
    <joint name="z" type="slide" axis="0 0 1" range=".031 .25"/>
    <geom type="box" pos="0 0 .048" size=".02 .075 .01" mass=".25"/>
    {fingers.replace("<joint type", '<joint name="left" type', 1).replace("<joint type", '<joint name="right" type', 1)}</body>
    <body pos="{x} 0 .025"><freejoint/><geom type="box" size=".025 .025 .025" rgba=".9 .03 .03 1" mass=".045"/></body>
    </worldbody><actuator>{motors}<position joint="left" kp="600" kv="7"/><position joint="right" kp="600" kv="7"/></actuator></mujoco>"""


def locate(rgb):
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    _, u = np.where((r > 55) & (r > 2 * g) & (r > 2 * b))
    if len(u) < 8:
        raise ValueError("target missing")
    return ((u.mean() + 0.5) / rgb.shape[1] - 0.5) * 2 * 0.65 * np.tan(np.deg2rad(27.5))


def steps(seed, model=None, camera=False):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.21, -0.09)
    dest = rng.uniform(0.09, 0.21)
    m = mj.MjModel.from_xml_string(scene(x))
    d = mj.MjData(m)
    d.qpos[:2] = [0, 0.16]
    mj.mj_forward(m, d)
    target = x
    if camera:
        with mj.Renderer(m, 192, 192) as renderer:
            renderer.update_scene(d, camera="top")
            target = locate(renderer.render())
    rows = []
    frames = []
    peak = 0
    for stage, (gx, gz, grip, steps) in enumerate(
        [
            (target, 0.16, 0, 18),
            (target, 0.034, 0, 15),
            (target, 0.034, 0.04, 9),
            (target, 0.16, 0.04, 17),
            (dest, 0.16, 0.04, 36),
            (dest, 0.034, 0.04, 16),
            (dest, 0.034, 0, 10),
            (dest, 0.16, 0, 16),
        ]
    ):
        for k in range(steps):
            err = np.array([gx, gz, grip, grip]) - d.qpos[:4]
            scale = np.array([0.015, 0.012, 0.008, 0.008])
            obs = np.column_stack(
                [
                    np.eye(4),
                    d.qpos[:4],
                    d.qvel[:4],
                    np.clip(err / scale, -2, 2),
                    np.full(4, stage / 8),
                    np.zeros((4, 8)),
                ]
            ).astype("f")
            if model is None:
                a = np.clip(err / scale, -1, 1)
            else:
                from .policy import act

                a = act(model, obs)
            rows.append((obs, a))
            d.ctrl[:] = np.clip(
                d.qpos[:4] + a * scale, [-0.3, 0.031, 0, 0], [0.3, 0.25, 0.043, 0.043]
            )
            mj.mj_step(m, d, nstep=60)
            peak = max(peak, d.qpos[6])
            frames.append(d.qpos.tolist())
            mj.mj_forward(m, d)
            yield m, d, stage, a, dest, peak
    error = np.linalg.norm(d.qpos[4:7] - [dest, 0, 0.025])
    return (
        dict(
            seed=seed,
            peak=float(peak),
            error=float(error),
            success=bool(peak > 0.1 and error < 0.025),
            camera_error=float(abs(target - x)),
        ),
        rows,
        frames,
    )


def run(seed, model=None, camera=False):
    stream = steps(seed, model, camera)
    while True:
        try:
            next(stream)
        except StopIteration as stop:
            return stop.value


if __name__ == "__main__":
    import json

    import torch

    from .policy import Policy
    from .train import fit

    torch.manual_seed(32)
    rows = [row for i in range(14) for row in run(i)[1]]
    x, a = map(np.stack, zip(*rows))
    np.savez_compressed("datasets/gantry_v1.npz", x=x, a=a)
    model = fit(Policy(), [dict(x=x, a=a)], 900, log="gantry")
    torch.save(
        dict(schema="gantry-v1", state=model.state_dict()), "checkpoints/gantry.pt"
    )
    results = []
    for seed in range(100, 110):
        metrics, _, frames = run(seed, model, True)
        results.append(metrics)
        if seed == 100:
            json.dump(frames, open("reports/gantry_trace.json", "w"))
    json.dump(results, open("reports/gantry.json", "w"), indent=2)
