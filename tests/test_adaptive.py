import numpy as np
import pytest
from fastapi.testclient import TestClient

from axiom.adaptive import experiment
from axiom.api import app
from axiom.discovery import Plant, identify, probes


@pytest.mark.parametrize("n", [2, 3, 5, 7])
def test_unknown(n):
    p = Plant(n, 99)
    b = identify([p.read()] + [p.advance(u) for u in probes(n, 99)])
    assert abs(b.length - p.length).max() < 0.001
    assert abs(b.mass - p.mass).mean() < 0.01
    assert abs(b.kp - p.kp).max() < 0.01
    assert abs(b.drag - p.drag).max() < 0.01
    assert b.dynamics.shape == (3, n * 2, n * 2)


def test_bad_probe():
    p = Plant(5, 2)
    with pytest.raises(ValueError):
        identify([p.read()] * 30)


def test_recovery():
    rows = list(experiment(7, 1000, 3))
    track = [r for r in rows if "body" in r]
    assert track[0]["injected"] == 0 and track[1]["injected"] == 3
    assert track[1]["failed"] == []
    assert track[-1]["failed"] == [3] and track[-1]["result"] == "Reached"
    assert any(r["masked"] for r in track)
    for r in track:
        if r["masked"]:
            assert r["command"][2] == 0
        assert np.shape(r["forecast"]["ghosts"]) == (3, 7, 2)
        assert np.shape(r["forecast"]["path"]) == (6, 2)
        assert max(map(abs, r["command"])) <= 1
        assert r["forecast"]["work"] >= 0


def test_healthy():
    trial = list(experiment(3, 1000))
    assert not any(r.get("failed") for r in trial)


def test_live():
    with TestClient(app) as client:
        with client.websocket_connect(
            "/api/v1/physics?kind=adaptive&n=3&joint=1"
        ) as sock:
            for _ in range(23):
                sock.send_text("step")
                packet = sock.receive_json()
            assert packet["forecast"]["candidates"] == 96
