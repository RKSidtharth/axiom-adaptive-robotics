import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from axiom.api import app
from axiom.parse import read
from axiom.policy import Policy, act, load
from axiom.robot import TEST, TRAIN, Arm, graph, lengths, xml
from axiom.shadow import Guard, mock
from axiom.tasks import parse
from axiom.train import fit


@pytest.mark.parametrize("n", range(2, 8))
def test_arm(n):
    e = Arm(n)
    x, _ = e.reset(seed=1)
    assert e.observation_space.contains(x)
    assert len(graph(e.m)) == n
    a = act(load(), x)
    assert a.shape == (n,) and abs(a).max() <= 1
    y, r, *_ = e.step(a)
    assert np.isfinite(r) and not np.array_equal(y, x)
    with pytest.raises(ValueError):
        e.step(a * np.nan)


def test_inputs(tmp_path):
    p = tmp_path / "arm.xml"
    p.write_text(xml(lengths(3)))
    assert len(read(p)) == 3
    p.write_text(
        '<robot><link name="a"/><link name="b"/><joint type="revolute"><parent link="a"/><child link="b"/><limit lower="-1" upper="1"/><axis xyz="0 0 1"/></joint></robot>'
    )
    assert read(p)[0]["mass"] is None
    p = tmp_path / "arm.yaml"
    p.write_text("lengths: [0.2, -0.2]")
    with pytest.raises(ValueError):
        read(p)
    with pytest.raises(ValueError):
        parse("push the object toward the marker", "gantry")


def test_padding():
    net = load()
    x = torch.randn(2, 6, 16)
    mask = torch.tensor([[True] * 3 + [False] * 3, [True] * 6])
    a = net(x, mask)[0]
    assert torch.allclose(a[0, :3], net(x[:1, :3])[0][0], atol=2e-6)
    assert not a[0, 3:].any()


def test_data():
    assert set(TRAIN).isdisjoint(TEST)
    for n in TRAIN:
        d = np.load(f"datasets/ik_v1_{n}.npz")
        assert d["x"].shape == (len(d["a"]), n, 16)
        assert d["seed"].max() < 500 and np.isfinite(d["x"]).all()
    net = Policy()
    w = net.token[0].weight.detach().clone()
    fit(net, [d], 3)
    assert not torch.equal(net.token[0].weight, w)


def test_inference(monkeypatch):
    import axiom.expert

    monkeypatch.setattr(axiom.expert, "expert", None)
    x = Arm().reset(seed=44)[0]
    np.testing.assert_array_equal(act(load(), x), act(load(), x))


@pytest.mark.parametrize(
    "args",
    [
        ([0], [0], [1.1], 0, 0),
        ([np.nan], [0], [0], 0, 0),
        ([0], [0], [0], 0, 0.3),
        ([2.7], [0], [1], 0, 0),
        ([0], [7], [0], 0, 0),
        ([0], [0], [0], 2, 1),
    ],
)
def test_reject(args):
    g = Guard(1)
    with pytest.raises(RuntimeError):
        g.check(*args)
    with pytest.raises(RuntimeError):
        g.check([0], [0], [0], 1, 1)


def test_shadow():
    g = Guard(1)
    g.estop()
    with pytest.raises(RuntimeError):
        g.check([0], [0], [0], 1, 1)
    assert mock()[1] == "watchdog"


def test_api():
    with TestClient(app) as c:
        assert c.get("/").is_success
        assert c.get("/api/v1/robots/9/morphology").status_code == 422
        assert c.post("/api/v1/training/start").status_code == 403
        assert c.get("/api/v1/benchmarks").json()["benchmark"]
        for n in (2, 3, 6):
            with c.websocket_connect(f"/api/v1/stream?n={n}&fault=dropout") as ws:
                for _ in range(3):
                    assert len(ws.receive_json()["action"]) == n
                assert "stop" in ws.receive_json()


def test_spatial():
    e = Arm(3, spatial=True)
    x, _ = e.reset(seed=11)
    z = e.tip[2]
    y, *_ = e.step(np.array([0, 1, 0]))
    assert x.shape == y.shape and abs(z - e.tip[2]) > 0.0001


def test_cell():
    from axiom.cell import locate, run

    assert run(100)[0]["success"]
    with pytest.raises(ValueError):
        locate(np.zeros((64, 64, 3)))


def test_forecast():
    from axiom.sequence import Forecast

    net = Forecast()
    net.load_state_dict(torch.load("checkpoints/sequence.pt", weights_only=True))
    assert net(torch.zeros(1, 3, 16), torch.zeros(1, 3, 3)).shape == (1, 3, 3)


def test_reward_and_success():
    e = Arm()
    e.reset(seed=0)
    e.goal = e.tip.copy()
    _, reward, done, _, info = e.step(np.zeros(3))
    assert done and info["success"] and abs(reward - 1) < 1e-5


def test_extension_models():
    from axiom.extensions import chassis

    assert chassis(True).nu == 8 and chassis(False).nu == 7
