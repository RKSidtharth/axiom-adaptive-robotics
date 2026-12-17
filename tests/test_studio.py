import json

import pytest
from fastapi.testclient import TestClient

from axiom.api import app
from axiom.worlds import simulate


@pytest.mark.parametrize(
    "kind", ["space", "reach", "recover", "push", "avoid", "place", "mobile", "gait"]
)
def test_world(kind):
    rows = list(simulate(kind))
    assert rows[-1]["result"]
    assert len(rows[-1]["pose"]) == len(rows[0]["shape"]) > 1
    assert all(a["t"] < b["t"] for a, b in zip(rows, rows[1:]))
    json.dumps(rows, allow_nan=False)


def test_watchdog():
    assert list(simulate("reach", fault="dropout"))[-1]["result"] == "Watchdog stop"


def test_studio():
    with TestClient(app) as c:
        assert c.get("/studio").is_success
        with c.websocket_connect("/api/v1/physics?kind=space&n=5") as ws:
            ws.send_text("step")
            assert len(ws.receive_json()["command"]) == 5


def test_recovery():
    frames = list(simulate("recover", fault="weak"))
    assert any("replanning" in f["status"] for f in frames)
