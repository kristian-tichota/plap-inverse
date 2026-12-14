from dataclasses import replace

import pytest
import torch

from plap_inverse import data, design
from plap_inverse.design import Design, Item, Settings
from plap_inverse.model import Network


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return Network(width=32, depth=1, heads=2, decoder=1, head="tiers").eval()


@pytest.fixture(scope="module")
def bank():
    return data.make_bank(data.TESTS["series"], 2, 16, seed=3)


def snapshot(bank, sensors=8, readings=3, seed=4):
    s = replace(data.TESTS["tiers"], n=(sensors * readings,) * 2, readings=(readings, readings), single=0.0, dropout=0.0,
                clean=0.0, labels=(("all", 1.0),), wrong=(0.0, 0.0), joining=(0.0, 0.0))
    return data.observe(bank, s, 1, torch.Generator().manual_seed(seed), rows=torch.zeros(1, dtype=torch.long))


def truth(bank, batch):
    return design.truth_of(batch, bank.field[0].double().numpy(), float(bank.h[0]), float(bank.t[0, -1]), bank.theta[0].double())


def world(bank, batch, settings, interval=1e-3, count=3):
    plan = Design(batch, settings)
    return plan, design.truth_world(batch, plan, settings, truth(bank, batch), interval, count, seed=5)


def test_allocation_stays_within_the_budget_and_buys_nothing_when_every_price_exceeds_it(net, bank):
    batch = snapshot(bank)
    loose = Settings(budget=6, cheap=1, expensive=3, draws=4, cells=8, threshold=0.0)
    out = design.search(net, batch, loose)
    assert out["purchases"] and out["spent"] <= 6 and out["spent"] == sum(p["price"] for p in out["purchases"])
    assert out["split"]["cheap"] + out["split"]["expensive"] == out["spent"] and len(out["curves"]["cheap"]["horizon"]) == 8
    assert all(abs(a - b) >= loose.gap - 1e-9 for p in out["purchases"] for q in out["purchases"] if p is not q
               and p["kind"] != "replace" and q["kind"] != "replace" for a in p["x"] for b in q["x"])
    staged = design.search(net, batch, replace(loose, share=0.3))
    first = design.search(net, batch, replace(loose, share=0.3, rounds=1))
    assert len(staged["rounds"]) > 1 and staged["curves"] == first["curves"] and staged["packs"] == first["packs"]
    poor = design.search(net, batch, replace(loose, budget=3, cheap=4, expensive=5))
    assert poor["purchases"] == [] and poor["spent"] == 0


def test_horizon_adds_future_readings_and_caps_readings_and_samples(net, bank):
    settings = Settings(horizon=4)
    batch = snapshot(bank)
    plan, w = world(bank, batch, settings)
    now, later = plan.inputs(w, [], False), plan.inputs(w, [], True)
    readings = lambda inputs: len(torch.unique(inputs["time"][0, :, 0]))
    assert readings(now) == 3 and readings(later) == 7 and later["x"].shape[1] == now["x"].shape[1] + 4 * 8
    lag = 10 ** later["time"][0, :, 1].double()
    assert torch.allclose(lag[later["time"][0, :, 0] == 1], torch.tensor(1e-3, dtype=torch.float64), rtol=1e-5)
    long = snapshot(bank, sensors=8, readings=15)
    plan, w = world(bank, long, settings)
    capped = plan.inputs(w, [], True)
    oldest = 10 ** long["time"][0, :, 1].double().max()
    assert readings(capped) == 16 and 10 ** capped["time"][0, :, 1].double().max() < oldest + 4e-3
    wide = snapshot(bank, sensors=40, readings=6)
    plan, w = world(bank, wide, settings)
    assert plan.inputs(w, [Item("pack", 0, (0.1, 0.5), 2.0)], True)["x"].shape[1] <= design.SAMPLES


def test_identical_candidates_score_identically_and_share_the_existing_readings(net, bank):
    settings = Settings(horizon=2)
    batch = snapshot(bank)
    plan, w = world(bank, batch, settings)
    elapsed = w.t + 2 * w.interval
    one, two = Item("sensor", 0, (0.4,), 1.0), Item("sensor", 0, (0.4,), 1.0)
    first, second = (design.score(net, plan.inputs(w, [item], True), w, "all", elapsed) for item in (one, two))
    assert torch.equal(first, second)
    other = design.score(net, plan.inputs(w, [Item("sensor", 1, (0.4,), 4.0)], True), w, "all", elapsed)
    assert not torch.equal(first, other)
    _, info = plan.inputs(w, [], True, detail=True)
    _, extra = plan.inputs(w, [one], True, detail=True)
    assert torch.equal(info["u"], extra["u"][:, ~extra["new"]])


def test_bought_sensors_carry_their_labels_and_read_from_the_latest_reading_on(net, bank):
    settings = Settings(horizon=3)
    batch = snapshot(bank)
    plan, w = world(bank, batch, settings)
    items = [Item("sensor", 1, (0.3,), 4.0), Item("pack", 0, (0.6, 0.8), 2.0), Item("replace", 1, (float(plan.xs[2]),), 4.0,
                                                                                  int(plan.ids[2]))]
    inputs, info = plan.inputs(w, items, True, detail=True)
    new = info["new"]
    assert int(new.sum()) == 4 * 4 and set(info["age"][new].tolist()) == {0.0, -w.interval, -2 * w.interval, -3 * w.interval}
    assert sorted(info["label"][new & (info["age"] == 0)].tolist()) == [1, 1, 2, 2]
    assert not (~new & (info["x"] == plan.xs[2])).any()
    _, now = plan.inputs(w, items, False, detail=True)
    assert set(now["age"][now["new"]].tolist()) == {0.0}
    labels = data.slot_labels(inputs["time"], inputs["mask"])[0]
    assert sorted(labels[len(plan.ids) - 1:len(plan.ids) + 3].tolist()) == [1, 1, 2, 2]


def test_the_immediate_input_without_purchases_reproduces_the_snapshot(net, bank):
    batch = snapshot(bank)
    plan, w = world(bank, batch, Settings(), count=1)
    same = plan.inputs(w, [], False)
    with torch.no_grad():
        a = net(batch["x"], batch["v"], batch["mask"], batch["scale"], time=batch["time"])
        b = net(same["x"], same["v"], same["mask"], same["scale"], time=same["time"])
    mask = batch["mask"][0]
    assert torch.allclose(a["field"], b["field"], atol=1e-4) and torch.allclose(a["t"], b["t"], atol=1e-4)
    assert same["x"].shape[1] == int(mask.sum())


def test_the_check_places_every_method_under_the_hidden_truth_at_equal_budget(net):
    settings = Settings(cheap=1, expensive=3, draws=4, cells=6, curves=False, threshold=0.0)
    out = design.validate(net, settings, 1, (3.0,))
    case = out["cases"][0]
    assert case["condition"] == {"stage": "before", "noise": "low", "labels": "known"} and set(case["realized"]) == set(design.METHODS)
    assert all({"field", "t", "cover", "score"} <= set(r) for r in case["realized"].values())
    assert case["split"]["cheap"] + case["split"]["expensive"] <= 3.0
    assert sum(i.price for i in design.grid_items(replace(settings, budget=3.0))) == 3.0
    assert set(out["summary"]["methods"]) == set(design.METHODS) and set(out["summary"]["tiers"]["stage: before"]) == {"3"}
