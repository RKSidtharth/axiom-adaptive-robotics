import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.websockets import WebSocketDisconnect

from .evaluate import frame
from .planning import Adaptive, Planner, dynamics, nn, t
from .policy import act, load
from .robot import Arm, graph

app = FastAPI(title="AXIOM · Simulation only")
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)
prefix = "/api/v1"
job = None


@app.middleware("http")
async def local(req: Request, call_next):
    if req.method == "POST" and req.headers.get("x-axiom") != "local":
        from fastapi.responses import Response

        return Response(status_code=403)
    return await call_next(req)


@app.get("/")
def index():
    return FileResponse(Path(__file__).with_name("dashboard.html"))


@app.get(prefix + "/robots/{n}/morphology")
def body(n: int):
    if not 2 <= n <= 7:
        raise HTTPException(422)
    e = Arm(n)
    return dict(nodes=graph(e.m), length=e.L.tolist())


@app.get(prefix + "/benchmarks")
def reports():
    return {
        s: json.loads(Path(f"reports/{s}.json").read_text())
        for s in [
            "benchmark",
            "planning",
            "ppo",
            "tasks",
            "push",
            "gantry",
            "extensions",
        ]
        if Path(f"reports/{s}.json").exists()
    }


@app.get(prefix + "/export/{name}")
def export(name: Literal["benchmark", "planning", "ppo", "tasks", "push"]):
    return FileResponse(f"reports/{name}.csv", filename=name + ".csv")


@app.get(prefix + "/training/jobs")
def status():
    path = Path("reports/live.jsonl" if job else "reports/train.jsonl")
    return dict(
        status=job.poll() if job else "archive",
        log=path.read_text().splitlines()[-60:] if path.exists() else [],
    )


@app.post(prefix + "/training/{action}")
async def control(action: Literal["start", "stop"]):
    global job
    if action == "start":
        if job and job.poll() is None:
            raise HTTPException(409)
        with open("reports/live.jsonl", "w") as f:
            job = subprocess.Popen(
                [sys.executable, "-c", 'from axiom.train import train; train("live")'],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
    elif job and job.poll() is None:
        job.terminate()
    return status()


@app.websocket(prefix + "/stream")
async def stream(
    ws: WebSocket,
    n: int,
    mode: Literal["direct", "plan", "adaptive", "live"] = "direct",
    fault: Literal["none", "weak", "payload", "dropout", "delay", "noise"] = "none",
    seed: int = 1000,
):
    if (
        ws.headers.get("origin") not in (None, "http://" + ws.headers["host"])
        or n not in range(2, 8)
        or seed not in range(100000)
        or (mode == "plan" and n != 3)
    ):
        await ws.close()
        return
    await ws.accept()
    e = Arm(
        n, payload=0.8 if fault == "payload" else 0, weak=0.24 if fault == "weak" else 1
    )
    x, _ = e.reset(seed=seed)
    if mode == "live" and not Path("checkpoints/live.pt").exists():
        await ws.send_json(dict(stop="Train a live model first"))
        await ws.close()
        return
    net = load("checkpoints/live.pt" if mode == "live" else "checkpoints/shared.pt")
    adaptive = Adaptive(net)
    if mode == "plan":
        nets = nn.ModuleList([dynamics() for _ in range(3)])
        nets.load_state_dict(t.load("checkpoints/world.pt", weights_only=True))
        planner = Planner(net, nets)
    for k in range(60):
        if k == 3 and fault in ["dropout", "delay"]:
            await ws.send_json(dict(stop="Simulated " + fault + " • halted"))
            break
        if fault == "noise":
            x[:, 0] += e.np_random.normal(0, 0.025, n)
        start = time.perf_counter()
        if mode == "plan":
            a = planner(e, x)
        elif mode == "adaptive":
            a = adaptive(e, x)
        else:
            a = act(net, x)
        ms = (time.perf_counter() - start) * 1000
        before = e.tip.copy()
        x, r, done, end, info = e.step(a)
        packet = dict(
            **frame(e, a),
            ms=ms,
            success=info["success"],
            attention=net.weights[0].tolist(),
            gain=getattr(adaptive, "gain", None),
            preview=planner.preview if mode == "plan" else None,
            actual=(e.tip - before).tolist(),
            done=done or end,
        )
        try:
            await ws.send_json(packet)
        except (WebSocketDisconnect, RuntimeError, OSError):
            return
        if done or end:
            break
        await asyncio.sleep(0.08)
    await ws.close()


@app.get("/studio")
def studio():
    return FileResponse(Path(__file__).with_name("studio.html"))


@app.get("/three.js")
def three():
    return FileResponse(
        Path(__file__).with_name("three.js"), media_type="text/javascript"
    )


@app.websocket(prefix + "/physics")
async def physics(
    ws: WebSocket,
    kind: Literal[
        "space",
        "reach",
        "push",
        "avoid",
        "place",
        "gait",
        "mobile",
        "recover",
        "adaptive",
    ] = "space",
    n: int = 3,
    seed: int = 1000,
    fault: Literal["none", "weak", "jam", "friction", "dropout"] = "none",
    length: float = 1.0,
    gravity: float = 9.81,
    vision: bool = False,
    joint: int = 0,
):
    from .worlds import simulate

    if (
        ws.headers.get("origin") not in (None, "http://" + ws.headers["host"])
        or not (
            2 <= n <= 7
            and 0 <= seed < 100000
            and 0.7 <= length <= 1.3
            and 0 <= gravity <= 20
        )
        or (kind == "space" and n < 3)
        or not 0 <= joint <= n
    ):
        await ws.close()
        return
    await ws.accept()

    def advance(iterator):
        return next(iterator, None)

    stream = simulate(kind, n, seed, fault, length, gravity, vision, joint)
    try:
        while await ws.receive_text() == "step":
            packet = await asyncio.to_thread(advance, stream)
            if packet is None:
                break
            await ws.send_json(packet)
            if packet["result"]:
                break
        await ws.close()
    except WebSocketDisconnect:
        return
    except Exception:
        import logging

        logging.getLogger("axiom").exception("Physics stream failed")
        await ws.send_json(
            {
                "error_message": "Simulation failed. For camera errors, turn off RGB or check EGL."
            }
        )
        await ws.close()
