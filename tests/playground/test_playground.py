import json
import math

import numpy as np
import torch
from starlette.testclient import TestClient

from plap_inverse import data, evaluate, playground
from plap_inverse.model import Network
from plap_inverse.monitor import app


def checkpoint(root, head="joint", name="a", step=7):
    (root / name).mkdir()
    torch.manual_seed(0)
    net = Network(width=16, depth=1, heads=2, head=head)
    config = {"width": 16, "depth": 1, "heads": 2, "head": head}
    torch.save({"model": net.state_dict(), "opt": {}, "step": step, "config": config, "calibration": {"curve": 0.47}},
               root / name / "state.pt")


def served(root):
    return TestClient(app(root))


def spec(**changes):
    cells = [4.0] * 100 + [7.0] * 100
    return {"cells": cells, "h": 2.0, "t": 0.02, "hit": 0.05, "layout": "uniform", "n": 32, "noise": "gauss", "level": 0.01,
            "seed": 3} | changes


def test_predict_and_solve(tmp_path):
    checkpoint(tmp_path)
    with served(tmp_path) as client:
        assert client.get("/").status_code == 200 and "faults" in client.get("/api/meta").json()["play"]
        pred = client.post("/api/play/predict", json={"run": "a", "x": [0.1, 0.4, 0.8], "u": [0.9, 0.5, 0.0]}).json()
        assert pred["step"] == 7 and len(pred["field"]) == len(pred["curve"]) == len(pred["jumps"]) == 64
        assert len(pred["samples"]) == 8 and len(pred["samples"][0]) == 64 and pred["level"] == 0.94
        guard = pred["range"]
        assert guard["trained"] == {"h": [0.03, 30.0], "p": [2.3, 12.0]} and guard["limits"] == evaluate.RANGE_LIMITS
        assert 0 <= guard["h"] <= 1 and 0 <= guard["p"] <= 1 and len(guard["h_free"]) == 3 and set(guard["flags"]) == {"h", "p"}
        sim = client.post("/api/play/solve", json={"cells": [3.0] * 200, "h": 1.0}).json()
        assert len(sim["t"]) == len(sim["front"]) == len(sim["u"]) and sim["hit"] > 0
        bad = client.post("/api/play/solve", json={"cells": [3.0], "h": 1.0})
        assert bad.status_code == 400 and "200 exponents" in bad.json()["error"]
        assert client.post("/api/play/predict", content=b"x" * (1 << 21)).status_code == 413
        assert client.post("/api/play/predict", json={"run": "..", "x": [0.1], "u": [0.5]}).status_code == 400
        assert client.post("/api/play/predict", json={"run": "a", "checkpoint": "u5", "x": [0.1], "u": [0.5]}).status_code == 400


def test_noise_scales_on_the_same_samples(tmp_path):
    checkpoint(tmp_path, head="noise")
    with served(tmp_path) as client:
        observed = lambda **c: client.post("/api/play/predict", json={"run": "a", "observe": spec(**{"noise": "ramp"} | c)}).json()["observed"]
        clean, one, two = observed(level=0.0), observed(level=0.01), observed(level=0.02)
        assert clean["x"] == one["x"] == two["x"] and len(one["x"]) == 32 and len(one["sigma"]) == 64
        assert np.allclose(np.subtract(two["u"], clean["u"]), 2 * np.subtract(one["u"], clean["u"]), atol=1e-6)
        assert one["kind"] == data.CLASSES.index("ramp") and one["present"] == [int(k == one["kind"]) for k in range(len(data.CLASSES))]
        hand = observed(x=[0.2, 0.5], noise="dense")
        assert hand["x"] == [0.2, 0.5] and hand["kind"] == data.CLASSES.index("outliers")
        assert len(observed(noise="novel_mix")["x"]) == 32
        mixed = observed(layers=3, extra="uniform")
        assert sum(mixed["present"]) == 2 and mixed["present"][data.CLASSES.index("uniform")] == 1


def test_series_faults_and_shared_errors_follow_the_settings(tmp_path):
    checkpoint(tmp_path, head="faults")
    checkpoint(tmp_path, name="b", step=9)
    errors = {"offset": 0.02, "gain": math.log10(1.1), "drift": -0.01, "clock": 0.05, "censor": 0.0}
    body = {"run": "a", "second": {"run": "b"}, "observe": spec(n=64, readings=4, window=0.5, fault={"type": "offset", "share": 0.5},
                                                              shared=errors)}
    with served(tmp_path) as client:
        out = client.post("/api/play/predict", json=body).json()
        seen = out["observed"]
        assert sorted(set(seen["reading"])) == [0, 1, 2, 3] and len(seen["profiles"]) == 4 and len(seen["x"]) == 64
        assert len(seen["sensors"]) == 16 and sum(s["family"] == "offset" for s in seen["sensors"]) == 8
        assert seen["shared"] == {k: v for k, v in errors.items() if v} and out["second"]["step"] == 9 and len(out["fault"]) >= 16
        moving = client.post("/api/play/predict", json=body | {"observe": body["observe"] | {"fixed": False}}).json()["observed"]
        assert all(s["family"] == "healthy" for s in moving.get("sensors", []))
        broken = client.post("/api/play/predict", json=body | {"second": {"run": "c"}}).json()
        assert "error" in broken["second"]


def test_an_errors_checkpoint_returns_noise_presence_and_shared_errors(tmp_path):
    checkpoint(tmp_path, head="errors")
    with served(tmp_path) as client:
        pred = client.post("/api/play/predict", json={"run": "a", "observe": spec(layers=2, shared={"offset": 0.01})}).json()
        assert len(pred["present"]) == len(pred["observed"]["present"]) == len(data.CLASSES)
        assert len(pred["shared"]) == len(data.SHARED) and all(len(q) == 4 and q[2] <= q[1] <= q[3] for q in pred["shared"])


def test_stated_facts_reach_network_a_with_their_truth_and_network_b_can_ignore_them(tmp_path):
    checkpoint(tmp_path, head="noise")
    facts = {"noise": "present", "family": "ramp", "healthy": True, "jumps": 2, "h": True, "flat": True}
    body = {"run": "a", "second": {"run": "a", "bare": True}, "observe": spec(facts=facts, shape={"jumps": 1, "flat": True})}
    with served(tmp_path) as client:
        out = client.post("/api/play/predict", json=body).json()
        truth = {f["key"]: f["true"] for f in out["observed"]["facts"]}
        assert truth == {"noise": True, "family": False, "healthy": True, "flat": True, "jumps": False, "h": True}
        assert out["field"] != out["second"]["field"]
        plain = client.post("/api/play/predict", json=body | {"observe": spec()}).json()
        assert plain["observed"]["facts"] == [] and plain["field"] == plain["second"]["field"] == out["second"]["field"]
        other = {"family": "other", "jumps": "some", "calibrated": False, "law": True}
        seen = client.post("/api/play/predict", json=body | {"observe": spec(facts=other, shape={"jumps": 1})}).json()["observed"]
        assert {f["key"]: f["true"] for f in seen["facts"]} == {"family": False, "calibrated": False, "law": True, "jumps": True}
        bad = client.post("/api/play/predict", json=body | {"observe": spec(facts={"jumps": 7})})
        assert bad.status_code == 400


def test_saved_cases_are_stored_with_the_runs(tmp_path):
    checkpoint(tmp_path)
    with served(tmp_path) as client:
        assert client.get("/api/play/saved").json() == {"saved": []}
        case = {"field": {"breaks": [], "segments": [[{"x": 0.5, "p": 4}]]}, "h": 0.0, "seed": 3}
        assert client.post("/api/play/saved", json={"name": "flat", "value": case}).json()["saved"] == [{"name": "flat", "value": case}]
        assert client.post("/api/play/saved", json={"name": "", "value": case}).status_code == 400
        assert client.post("/api/play/saved", json={"name": "two", "value": [1]}).status_code == 400
    with served(tmp_path) as client:
        assert [i["name"] for i in client.get("/api/play/saved").json()["saved"]] == ["flat"]
        assert client.post("/api/play/saved", json={"name": "flat", "value": None}).json() == {"saved": []}


def test_sensor_tiers_suggestions_and_placement_follow_the_settings(tmp_path):
    checkpoint(tmp_path, head="tiers")
    tiers = {"share": 0.5, "multiplier": 0.05, "labels": "correct", "cheap": 0.0, "expensive": 0.0}
    case = spec(n=32, readings=4, window=0.5, tiers=tiers)
    settings = {"budget": 5, "cheap": 1, "expensive": 3, "draws": 4, "cells": 8, "threshold": 0.0, "horizon": 2}
    with served(tmp_path) as client:
        seen = client.post("/api/play/predict", json={"run": "a", "observe": case}).json()["observed"]
        sensors = seen["sensors"]
        assert len(sensors) == 8 and sum(s["tier"] == 1 for s in sensors) == 4
        assert all(s["tier_label"] == s["tier"] + 1 for s in sensors) and min(seen["sigma"]) > -5
        out = client.post("/api/play/suggest", json={"run": "a", "observe": case, "design": settings}).json()
        assert out["step"] == 7 and len(out["x"]) == 8 and len(out["curves"]["expensive"]["immediate"]) == 8
        assert out["purchases"] and out["spent"] <= 5 and out["interval"] > 0
        body = {"run": "a", "observe": case, "design": settings, "purchases": out["purchases"], "interval": out["interval"]}
        placed = client.post("/api/play/place", json=body).json()
        assert len(placed["bought"]) == sum(len(p["x"]) for p in out["purchases"] if p["kind"] != "replace") + \
            sum(p["kind"] == "replace" for p in out["purchases"])
        assert set(placed["change"]) >= {"field", "t", "cover", "score_p(x)"} and len(placed["with"]["estimate"]["field"]) == 64
        assert client.post("/api/play/suggest", json={"run": "a", "observe": case, "design": {"target": "x"}}).status_code == 400
        assert client.post("/api/play/place", json=body | {"interval": 0}).status_code == 400


def test_flexes_are_observed_as_the_playground_shows_them_and_scored():
    first = playground.FLEXES["flexes"][0]
    spec = playground.flex_spec(first)
    assert spec["n"] == first["settings"]["count"] and spec["seed"] == first["seed"] and spec["readings"] == 1
    assert spec["level"] == 10 ** first["settings"]["noise"] and len(spec["cells"]) == 200
    cases = playground.flex_cases()
    assert {k: len(v) for k, v in cases.items()} == {"inside": 9, "beyond": 11}
    scores = evaluate.flex_scores(Network(16, 1, 2, head="physics").eval(), cases)
    assert set(scores) == {"inside", "beyond", *(f"case{i}" for i in range(20))} and scores["inside"]["field"] > 0
    told = playground.flex_cases(("h", "t"))["inside"][0][1]["facts"]
    assert told.any() and not cases["inside"][0][1]["facts"].any()


def test_reference_shows_converged_cached_posteriors_beside_the_network(tmp_path, monkeypatch):
    from plap_inverse import exact
    from plap_inverse.train import observation_key

    checkpoint(tmp_path)
    post = {"field_q": [[7.0, 7.5, 8.0]] * 64, "jumps": [0.0] * 64, "lh_q": [0.0] * 3, "t_q": [-2.0, -1.5, -1.0],
            "front_q": [0.3, 0.4, 0.5], "log": {"p_q_soft": [0.5] * 63 + [-math.inf], "h_soft": None, "t_soft": -1.0},
            "converged": True}
    folder = tmp_path / ".reference" / f"exact-{exact.VERSION}-{observation_key(exact.WORLD)}-2"
    with served(tmp_path) as client:
        assert client.post("/api/play/reference", json={"run": "a"}).json() == {"rungs": []}
        folder.mkdir(parents=True)
        (folder / "ht.json").write_text(json.dumps([post, post | {"converged": False}]))
        out = client.post("/api/play/reference", json={"run": "a"}).json()
        assert [(r["key"], r["count"]) for r in out["rungs"]] == [("ht", 1)] and out["step"] == 7 and len(out["gaps"]) == 1
        assert out["posterior"]["log"][-1] is None and out["gaps"][0]["h"] is None and out["gaps"][0]["t"] is not None
        assert len(out["network"]["field"]) == len(out["network"]["log"]) == 64 and len(out["frame"]["x"]) >= 4
        assert "Boundary value h" in out["frame"]["facts"]
        assert client.post("/api/play/reference", json={"run": "a", "rung": "jump-h"}).status_code == 400
        assert client.post("/api/play/reference", json={"run": "a", "index": 1}).status_code == 400
    assert json.loads((tmp_path / "a" / "reference.json").read_text())["rungs"]["ht"]["predictions"][0] == out["network"]

    def unloaded(model):
        raise AssertionError("the stored view was not used")

    monkeypatch.setattr(playground.Model, "get", unloaded)
    with served(tmp_path) as client:
        assert client.post("/api/play/reference", json={"run": "a"}).json() == out


def test_interactive_arrival_uses_the_same_support_bounds_as_training():
    field = np.repeat([12.0, 2.3], [100, 100])
    h = 0.03
    sim = playground.simulate(field.tolist(), h)
    solved = data.solve_fields(field[None], np.array([h]), threads=1)
    assert sim["hit"] == data.solved_hit(solved, 0) >= solved["earliest"][0]
    assert np.all(np.diff(sim["front"]) >= 0)
    times = np.array([sim["hit"] * 0.5, sim["hit"]])
    bank = playground.bank(field, h, times, solved)
    assert (bank.front[0] >= 1).tolist() == [False, True]
