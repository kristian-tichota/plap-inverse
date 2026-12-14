import json
from pathlib import Path

from starlette.testclient import TestClient

from plap_inverse.monitor import app, command


def legacy_run(root: Path, name: str, status: str) -> Path:
    run = root / name
    run.mkdir()
    (run / "live.json").write_text(json.dumps({"status": status, "step": 40, "steps": 60, "note": "Training finished.", "updated": 1.0}))
    (run / "config.json").write_text(json.dumps({"name": name, "steps": 60, "no_compile": True, "tests": {}}))
    return run


def test_runs_written_before_kit_keep_their_status(tmp_path):
    legacy_run(tmp_path, "old", "finished")
    legacy_run(tmp_path, "cut", "running")
    with TestClient(app(tmp_path)) as client:
        runs = {r["name"]: r for r in client.get("/api/runs").json()}
        assert runs["old"]["state"] == "finished" and runs["cut"]["state"] == "lost"
        live = runs["old"]["live"]
        assert (live["done"], live["total"], live["message"]) == (40, 60, "Training finished.")
        assert client.get("/api/runs/old").json()["config"]["no_compile"] is True


def test_nested_log_rows_are_flattened(tmp_path):
    run = legacy_run(tmp_path, "old", "finished")
    rows = [{"kind": "train", "step": 50, "loss": 3.0, "parts": {"p": 1.0, "h": 2.0}},
            {"kind": "train", "step": 60, "loss": 6.0, "parts": {"field": 1.0, "joint": 5.0}},
            {"kind": "train", "step": 70, "loss": 1.0, "parts": {"field": 1.0, "joint": 5.0}},
            {"kind": "eval", "step": 50, "sets": {"standard": {"p": 0.5, "cover": {"p": 0.9}}}, "speed_us": 80.0}]
    (run / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with TestClient(app(tmp_path)) as client, client.websocket_connect("/api/live") as ws:
        ws.send_text(json.dumps({"id": "l", "sub": "log", "run": "old", "file": "log.jsonl"}))
        train, old, new, ev = json.loads(ws.receive_text())["rows"]
        assert train["parts.field"] == 1.0 and train["parts.h"] == 2.0 and "parts" not in train
        assert old["loss"] == 1.0 and new["loss"] == 1.0
        assert ev["sets.standard.field"] == 0.5 and ev["sets.standard.cover.field"] == 0.9


def test_meta_marks_the_live_parameters(tmp_path):
    with TestClient(app(tmp_path)) as client:
        meta = client.get("/api/meta").json()
        live = {s["name"]: s["live"] for s in meta["schema"]}
        assert live["lr"] and live["eval_every"] and live["stream"] and live["steps"] and live["tiers"] and not live["width"]
        assert meta["presets"] == ["standard", "short", "smoke"]
        assert {j["name"] for j in meta["jobs"]} == {"headroom", "compare", "exact", "placement"} and meta["backups"]
        assert meta["preset_values"]["smoke"]["compile"] is False
        assert client.post("/api/runs", json={"name": "a", "values": {"lr": 5}}).status_code == 400
        res = client.post("/api/runs", json={"name": "b", "values": {"width": 30, "heads": 8}})
        assert res.status_code == 400 and "heads" in res.json()["errors"]
        assert client.get("/static/monitor.js").status_code == 200


def test_command_passes_the_saved_parameters(tmp_path):
    cmd = command(tmp_path / "a", {"steps": 5, "lr": 0.001, "no_compile": True, "tests": {}})
    assert cmd[1:5] == ["-m", "plap_inverse.train", "a", "--runs"] and cmd[5] == str(tmp_path.resolve())
    assert "--resume" in cmd and "--no-compile" in cmd
    assert cmd[cmd.index("--steps") + 1] == "5" and cmd[cmd.index("--lr") + 1] == "0.001"


def test_a_stopped_run_accepts_only_growth_its_checkpoint_supports(tmp_path):
    import torch

    from plap_inverse.model import Network

    with TestClient(app(tmp_path)) as client:
        assert client.post("/api/runs", json={"name": "c", "values": {"width": 16, "depth": 1, "heads": 2}}).status_code == 200
        config = {"width": 16, "depth": 1, "heads": 2, "head": "noise"}
        torch.save({"model": Network(16, 1, 2).state_dict(), "config": config, "step": 3}, tmp_path / "c" / "state.pt")
        bad = client.post("/api/runs/c/params", json={"width": 24, "heads": 2})
        assert bad.status_code == 400 and "whole factor" in bad.json()["errors"]["width"]
        assert client.post("/api/runs/c/params", json={"heads": 4}).status_code == 400
        assert client.post("/api/runs/c/params", json={"width": 32, "depth": 3, "steps": 9}).status_code == 200
        assert client.post("/api/runs/c/params", json={"head": "errors"}).status_code == 200
        faults = config | {"width": 32, "depth": 3, "head": "faults"}
        torch.save({"model": Network(32, 3, 2, head="faults").state_dict(), "config": faults, "step": 3}, tmp_path / "c" / "state.pt")
        assert client.post("/api/runs/c/params", json={"head": "errors"}).status_code == 200
        assert client.post("/api/runs/c/params", json={"head": "tiers"}).status_code == 200
        assert client.post("/api/runs/c/params", json={"head": "legacy"}).status_code == 400
        assert client.post("/api/runs/c/params", json={"width": 48, "heads": 3, "decoder": 3}).status_code == 200
        assert client.post("/api/runs/c/params", json={"width": 48, "heads": 3, "decoder": 1}).status_code == 400
