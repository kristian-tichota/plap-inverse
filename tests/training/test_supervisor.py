import json

import torch
from kit import params as P
from kit import read_json
from kit import runs as R
from kit.testing import wait

from plap_inverse.data import CALIBRATION_MIX, CLASSES, FACTS, SHARED
from plap_inverse.model import INPUTS, Network
from plap_inverse.monitor import app
from plap_inverse.params import Params
from plap_inverse.train import bank_key, decay_start, grown_moments, listing, padded_moments, rewarms, schedule

TINY = dict(steps=100000, batch=32, log_every=5, eval_every=100000, width=16, depth=1, heads=2, compile=False,
            bank=16, times=16, test=8, fit_count=4, threads=2, stream=0)


def rows(run, kind):
    text = (run / "log.jsonl").read_text() if (run / "log.jsonl").exists() else ""
    return [r for r in map(json.loads, text.splitlines()) if r.get("kind") == kind]


def saved_step(run):
    return ((read_json(run / "live.json") or {}).get("saved") or {}).get("step", 0)


def test_supervised_run_applies_live_changes_and_stops_with_a_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    run, fork, anew = tmp_path / "tiny", tmp_path / "fork", tmp_path / "anew"
    sup = app(tmp_path).supervisor
    sup.create("tiny", TINY)
    (run / "live.json").write_text(json.dumps({"status": "finished", "note": "from before kit"}))
    sup.start("tiny")
    try:
        wait(lambda: rows(run, "train"), timeout=60)
        sup.configure("tiny", {"lr": 0.001, "faulty": 0.2})
        wait(lambda: read_json(run / "config.json")["lr"] == 0.001, timeout=60)
        sup.configure("tiny", {"mixed": 0.25})
        wait(lambda: read_json(run / "config.json")["mixed"] == 0.25, timeout=60)
        sup.save("tiny")
        wait(lambda: saved_step(run) > 0, timeout=60)
        manual = saved_step(run)
        sup.configure("tiny", {"save_every": 7})
        wait(lambda: (s := saved_step(run)) > manual and s % 7 == 0, timeout=60)
        assert [r["step"] for r in rows(run, "eval")] == [0]
        sup.stop("tiny")
        wait(lambda: R.state(run) == "stopped", timeout=60)
        old = torch.load(run / "state.pt")
        first = old["step"]
        del old["config"]["single"]
        torch.save(old, run / "state.pt")
        sup.configure("tiny", {"width": 32, "depth": 2, "head": "faults", "eval_every": 10})
        sup.start("tiny")
        wait(lambda: any(r["step"] > first for r in rows(run, "eval")), timeout=60)
        sup.stop("tiny")
        wait(lambda: R.state(run) == "stopped", timeout=60)
        old = torch.load(run / "state.pt")
        del old["config"]["mixed"], old["config"]["common"], old["config"]["facts"]
        torch.save(old, run / "state.pt")
        sup.branch("fork", "tiny", {"single": 0.25, "head": "errors"})
        sup.start("fork")
        source = torch.load(run / "state.pt")["step"]
        wait(lambda: any(r["step"] > source for r in rows(fork, "eval")), timeout=60)
        sup.stop("fork")
        wait(lambda: R.state(fork) == "stopped", timeout=60)
        sup.branch("anew", "fork", {"head": "tiers"}, restart=True)
        sup.start("anew")
        wait(lambda: rows(anew, "train"), timeout=60)
        sup.configure("anew", {"tiers": 0.25})
        wait(lambda: any(r["mark"] == "tiers 0.5 → 0.25" for r in rows(anew, "mark")), timeout=60)
        wait(lambda: rows(anew, "eval"), timeout=60)
        sup.stop("anew")
        wait(lambda: R.state(anew) == "stopped", timeout=60)
    finally:
        for name, d in (("tiny", run), ("fork", fork), ("anew", anew)):
            if d.exists() and R.state(d) in ("starting", "running", "stopping"):
                sup.kill(name, grace=0.05)
    state = torch.load(run / "state.pt")
    Network(32, 2, 2, head="faults").load_state_dict(state["model"])
    assert state["step"] > first > 0 and state["config"]["width"] == 32 and state["warm_from"] == first
    Network(32, 2, 2, head="faults").load_state_dict(state["ema"])
    assert state["ema_from"] == first and state["serve"] in ("ema", "model")
    assert {"raw.loss", "ema.loss", "averaged", "attention.max", "attention.0"} <= set(P.flatten(rows(run, "eval")[-1]))
    marks = [r["mark"] for r in rows(run, "mark")]
    assert any(r["mark"] == "lr 0.0003 → 0.001" and not r.get("reset") for r in rows(run, "mark"))
    assert any(r["mark"] == "mixed 0.5 → 0.25" and r["reset"] for r in rows(run, "mark"))
    assert any("grew to width 32" in m for m in marks) and not any("faulty" in m for m in marks)
    series = "training batches include series readings from here"
    assert any(r["mark"] == series and r["reset"] for r in rows(run, "mark"))
    assert any("sensor faults" in r["mark"] and r.get("reset") for r in rows(run, "mark"))
    report = read_json(run / "faults.json")
    assert report["classes"][0] == "healthy" and report["types"] and report["confusion"]
    assert rows(run, "eval")[-1]["sets.faults.fault.found"] is not None
    assert any(not torch.equal(state["ema"][k], v) for k, v in state["model"].items() if v.is_floating_point())
    assert (run / "state.pt.1").exists()
    sample = read_json(run / "sample.json")
    assert sample["frame"]["x"] and len(sample["prediction"]["field"]) == 64 and sample["frame"]["truth"]["sigma"]
    assert rows(run, "eval")[-1]["step"] <= state["step"] and state["calibration"]["curve"] is not None
    live = read_json(run / "live.json")
    assert live["message"].startswith("Stopped at step") and "status" not in live and "note" not in live
    assert "start" in (run / "console.txt").read_text()
    branched = torch.load(fork / "state.pt")
    Network(32, 2, 2, head="errors").load_state_dict(branched["model"])
    assert branched["run"] == "fork" and branched["warm_from"] == branched["ema_from"] == state["step"]
    grow = "outputs faults → errors with noise presence and shared errors; optimizer moments kept"
    assert any(r["mark"] == grow and r["reset"] for r in rows(fork, "mark")) and not (run / "errors.json").exists()
    errors = read_json(fork / "errors.json")
    assert [r["family"] for r in errors["families"]] == list(CLASSES) and [r["name"] for r in errors["shared"]] == list(SHARED)
    assert errors["families"][1]["label"] == "Gaussian" and errors["shared"][2]["label"] == "Baseline drift"
    scores = rows(fork, "eval")[-1]
    assert scores["sets.standard.present.f1"] is not None and scores["sets.series.shared.alarm"] is not None
    assert {"sets.shared.present.exact", "sets.shared.shared.found", "sets.shared.shared.cover"} <= set(scores)
    drawn = read_json(fork / "sample.json")
    assert len(drawn["prediction"]["present"]) == len(CLASSES) and len(drawn["frame"]["truth"]["present"]) == len(CLASSES)
    assert [len(entry) for entry in drawn["prediction"]["shared"]] == [4] * len(SHARED)
    restarted = torch.load(anew / "state.pt")
    first_rows = [r for r in map(json.loads, (anew / "log.jsonl").read_text().splitlines())]
    assert restarted["step"] < 100 and restarted["run"] == "anew" and min(r["step"] for r in first_rows) == 0
    assert "counting from 0" in rows(anew, "mark")[0]["mark"]
    Network(32, 2, 2, head="tiers").load_state_dict(restarted["model"])
    tiers = ("outputs errors → tiers with sensor quality; training data include sensor tiers and late-joining sensors "
             "from here; optimizer moments kept")
    assert any(r["mark"] == tiers and r["reset"] for r in rows(anew, "mark"))
    assert not any("tiers" in r["mark"] for r in rows(fork, "mark"))
    assert any(r["mark"] == "tiers 0.5 → 0.25" and r["reset"] for r in rows(anew, "mark"))
    scored = P.flatten(rows(anew, "eval")[0])
    assert {"sets.tiers.tier.accuracy", "sets.precise.tier.cover"} <= set(scored)
    assert "sets.series.tier.accuracy" not in scored
    assert "parts.tier" in rows(anew, "train")[0] and len(read_json(anew / "sample.json")["prediction"]["tier"]) == 128
    examples = read_json(fork / "examples.json")
    shown = [f for f in examples["frames"] if f["set"] == "shared"][0]["truth"]
    assert len(shown["shared"]) == len(shown["shared_size"]) == len(SHARED) and examples["shared"][4] == "Detection limit"
    assert all((size is None) == (not on) for on, size in zip(shown["shared"], shown["shared_size"]))
    branch = [r for r in rows(fork, "mark") if r["mark"].startswith("branched from tiny")]
    assert len(branch) == 1 and branch[0]["reset"] and "series" not in branch[0]["mark"]
    assert branch[0]["mark"].endswith("training batches include mixed noise, shared errors and stated facts from here")
    facts = read_json(fork / "facts.json")
    assert [g["key"] for g in facts["groups"]] == list(FACTS) and facts["reference"]["stated"][0] == "family"
    assert facts["reference"]["count"] > 0 and facts["reference"]["nats"] is not None
    assert all(g["count"] > 0 and g["nats"] is not None for g in facts["groups"] if g["key"] in ("noise", "law", "h", "t"))
    assert facts["groups"][FACTS.index("t")]["wrong"]["count"] == facts["rows"]
    assert {"facts.all", "facts.t", "flex_told.inside.field"} <= set(P.flatten(rows(fork, "eval")[-1]))
    assert any(r["mark"] == "single 0.5 → 0.25" and r["reset"] for r in rows(fork, "mark"))
    assert read_json(fork / "config.json")["single"] == 0.25 and rows(fork, "train")[0]["step"] <= state["step"]
    tests = read_json(run / "tests.json")
    assert tests["standard"]["split"] == "trained" and tests["cauchy"] == tests["cauchy"] | {"split": "held out", "unknown": True}
    assert tests["unseen"]["group"] == "faults" and tests["long"]["group"] == "readings"
    assert tests["clock_out"]["group"] == "shared" and tests["stack"]["group"] == "noise" and not tests["novel_mix"]["unknown"]
    assert tests["failing"]["group"] == "tiers" and tests["mislabeled"]["split"] == "trained"
    assert (tmp_path / ".bank" / f"{bank_key(CALIBRATION_MIX, 8, 16, 40_001)}.pt").exists()
    strata = read_json(run / "calibration.json")["strata"]
    assert [r["label"] for r in strata["families"]] == ["1", "2–3"] and strata["shared"][0]["label"] == "none"
    assert {"sets.mixed.field", "sets.shared.field"} <= set(rows(run, "eval")[-1])
    assert listing(["a"]) == "a" and listing(["a", "b", "c"]) == "a, b and c"


def test_the_target_sets_a_constant_rate_then_a_decay_and_a_later_target_warms_up_again():
    assert decay_start(Params(steps=1000)) == 1000 and schedule(999, Params(steps=1000, warmup=100)) == 1.0
    args = Params(steps=1000, warmup=100, warmdown=0.2)
    assert decay_start(args) == 800 and schedule(49, args) == 0.5 and schedule(500, args) == 1.0
    assert schedule(850, args) == 0.5 and schedule(1000, args) == 0.0 and schedule(649, args, warm_from=600) == 0.5
    assert schedule(900, Params(steps=1000, warmup=100, warmdown=0.2, warmdown_shape="linear")) == 0.5
    state = {"step": 900, "decay_from": 800}
    assert not rewarms(state, args) and rewarms(state, Params(steps=2000, warmdown=0.2))
    assert not rewarms({"step": 700, "decay_from": None}, Params(steps=2000))


def test_optimizer_state_from_before_the_deviation_inputs_continues():
    net = Network(16, 1, 2)
    opt = torch.optim.AdamW(net.parameters())
    sum(p.sum() for p in net.parameters()).backward()
    opt.step()
    names = [name for name, _ in net.named_parameters()]
    saved = opt.state_dict()
    for name in INPUTS:
        moments = saved["state"][names.index(name)]
        moments["exp_avg"], moments["exp_avg_sq"] = moments["exp_avg"][:, :-1], moments["exp_avg_sq"][:, :-1]
    opt.load_state_dict(padded_moments(net, saved))
    opt.step()
    for name in INPUTS:
        second = opt.state[net.get_parameter(name)]["exp_avg_sq"]
        assert torch.allclose(second[:, -1], torch.tensor(1e-3)) and torch.allclose(second[:, 0], torch.tensor(1.999e-3))
    grown = Network(16, 1, 2, head="tiers")
    grown.load_state_dict(net.state_dict(), strict=False)
    more = torch.optim.AdamW(grown.parameters())
    more.load_state_dict(padded_moments(grown, opt.state_dict(), [name for name, _ in net.named_parameters()]))
    sum(p.sum() for p in grown.parameters()).backward()
    more.step()
    assert int(more.state[grown.embed[0].weight]["step"]) == 3 and int(more.state[grown.quality[-1].weight]["step"]) == 1
    wide = Network(24, 1, 3, decoder=3, head="tiers")
    widest = torch.optim.AdamW(wide.parameters())
    widest.load_state_dict(grown_moments(wide, more.state_dict(), [name for name, _ in grown.named_parameters()]))
    first, added = widest.state[wide.embed[2].weight], widest.state[wide.decoder.layers[2].linear2.weight]
    assert torch.equal(first["exp_avg"][:16, :16], more.state[grown.embed[2].weight]["exp_avg"])
    assert not added["exp_avg"].any() and added["exp_avg_sq"].min() > 0 and len(widest.state) == len(list(wide.parameters()))
