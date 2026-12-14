"""Checks of the standalone package, including the inference export."""

import hashlib
from pathlib import Path

import pytest
import torch
from starlette.testclient import TestClient

from kit import read_json
from kit.supervisor import Refused
from plap_inverse.model import Network
from plap_inverse.monitor import app, command
from plap_inverse.params import Params
from plap_inverse.train import train


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import assets
    import export
    import install
    return assets, export, install


def test_frozen_run_is_inference_only(tmp_path, monkeypatch, scripts):
    assets, export, install = scripts
    monkeypatch.setattr(assets, "ROOT", tmp_path)
    net = Network(32, 1, 2, decoder=2, head="physics")
    state = {
        "config": {"width": 32, "depth": 1, "heads": 2, "decoder": 2, "head": "physics",
                   "unused": "not for export"},
        "step": 25, "model": {}, "ema": net.state_dict(), "serve": "ema",
        "opt": {}, "run": "local", "calibration": {"curve": 0.47},
    }
    frozen = export.inference(state)
    assert set(frozen) == {"config", "step", "serve", "ema", "calibration", "inference_only"}
    assert "unused" not in frozen["config"]
    assert frozen["calibration"] == {"curve": 0.47}
    assert all(torch.equal(t, frozen["ema"][name]) for name, t in net.state_dict().items())
    path = tmp_path / assets.MODEL
    torch.save(frozen, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "SHA256SUMS").write_text(f"{digest}  {assets.MODEL}\n")
    runs = tmp_path / "runs"
    install.install(path, runs)
    run = runs / "pretrained"
    with pytest.raises(SystemExit, match="already exists"):
        install.install(path, runs)
    with pytest.raises(Refused, match="inference"):
        command(run, read_json(run / "config.json"))
    with pytest.raises(ValueError, match="inference"):
        train(run, Params())
    with TestClient(app(runs)) as client:
        assert client.get("/api/runs").json()[0]["live"]["inference_only"]
        response = client.post("/api/play/predict", json={"run": "pretrained",
                               "x": [0.1, 0.4, 0.6], "u": [0.7, 0.2, 0.0]})
        assert response.status_code == 200 and len(response.json()["field"]) == 64
    path.write_bytes(b"partial download")
    with pytest.raises(SystemExit, match="checksum"):
        install.install(path, tmp_path / "other")


def test_two_exponents_indistinguishable_before_the_jump(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from infer import example
    x, u = example()
    assert x.shape == u.shape == (20,)
    assert 0 < min(x) < 0.7 < max(x) < 1
