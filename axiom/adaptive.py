"""Combined discovery, diagnosis and bounded recovery for virtual planar arms."""

from functools import lru_cache

import numpy as np

from .discovery import Monitor, Plant, chain, identify, probes
from .foresight import Search, neural
from .policy import load
from .worlds import snapshot


@lru_cache(maxsize=1)
def policy():
    return load()


def experiment(n, seed, joint=0, mode="full", audit=None):
    plant = Plant(n, seed)
    samples = [plant.read()]
    for u in probes(n, seed):
        samples.append(plant.advance(u))
        yield snapshot(
            plant.m,
            plant.d,
            u,
            "Probing joint response",
            phase="Probe",
            progress=len(samples) - 1,
        )
    try:
        b = identify(samples)
    except ValueError:
        yield snapshot(
            plant.m, plant.d, np.zeros(n), "Fit rejected", result="Calibration stopped"
        )
        return
    if audit is not None:
        audit.update(
            length_mm=float(abs(plant.length - b.length).mean() * 1000),
            mass_g=float(abs(plant.mass - b.mass).mean() * 1000),
            gain_error=float(abs(plant.kp - b.kp).mean()),
            drag_error=float(abs(plant.drag - b.drag).mean()),
        )
    monitor = Monitor(b)
    search = Search(seed)
    r = samples[-1]
    rng = np.random.default_rng(seed + 94000)
    # Only the test harness uses ground truth for sampling reachable goals.
    for _ in range(100):
        goal = chain(rng.uniform(-1.2, 1.2, n), plant.length)[-1]
        if np.linalg.norm(goal - r.tip) > 0.27:
            break
    obstacle = (goal + r.tip) * 0.5
    prev = np.zeros(n)
    public = b.public()
    for k in range(60):
        if k == 1 and joint:
            plant.fail(joint - 1)
        prior = neural(policy(), b, r, prev, goal)
        predicted = None
        locked = monitor.disabled.copy() if mode != "blind" else np.zeros(n, bool)
        if mode == "direct":
            u = prior.copy()
            u[locked] = 0
        else:
            u, predicted = search.plan(b, r, prior, locked, goal, prev, obstacle)
        nxt = plant.advance(u)
        monitor.update(r, nxt)
        failed = np.flatnonzero(monitor.disabled) + 1
        state = (
            "Replanning"
            if locked.any()
            else ("Fault isolated" if failed.size else "Tracking")
        )
        err = float(np.linalg.norm(nxt.tip - goal))
        # Virtual exclusion disk, tool only, checked along the inter-sample chord.
        delta = nxt.tip - r.tip
        closest = r.tip + delta * np.clip(
            (obstacle - r.tip) @ delta / (delta @ delta + 1e-12), 0, 1
        )
        collision = np.linalg.norm(closest - obstacle) < 0.052
        result = (
            "Zone entered"
            if collision
            else "Reached"
            if err < 0.035
            else "Timeout"
            if k == 59
            else None
        )
        forecast_error = (
            float(np.linalg.norm(nxt.tip - predicted["path"][0])) if predicted else None
        )
        yield snapshot(
            plant.m,
            plant.d,
            u,
            state,
            [*goal, 0.06],
            err,
            result,
            body=public,
            phase=state,
            failed=failed.tolist(),
            forecast=predicted,
            forecast_error=forecast_error,
            obstacle=obstacle.tolist(),
            step=k + 1,
            injected=joint if k >= 1 else 0,
            masked=(np.flatnonzero(locked) + 1).tolist(),
        )
        if result:
            break
        prev = u
        r = nxt
