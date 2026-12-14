import math
from dataclasses import replace

import numpy as np
import plap
import torch
from scipy import stats

from kit.testing import wait

from plap_inverse import data
from plap_inverse.data import (CLASSES, FAMILIES, HELD, NOVEL, POOL, QUERY_X, TESTS, TRAIN, Stream, corrupt, counts,
                               interpolate, make_bank, observe, positions, split, take_rows)
from plap_inverse.train import bank_key


def test_constant_fields_follow_the_self_similar_solution_at_every_reading():
    scenario = replace(TRAIN, jumps=(1,), kinds=(1, 0, 0), zeta=(0.3, 0.9), pre=1.0, clean=1.0, single=0.25, faulty=0.0,
                       common=0.0, tiers=0.0)
    bank = make_bank(scenario, 6, 32, seed=1)
    batch = observe(bank, scenario, 24, torch.Generator().manual_seed(2))
    targets = {name: value.double().numpy() for name, value in batch["targets"].items()}
    assert (batch["readings"] > 1).sum() >= 8
    for i in range(24):
        m = batch["mask"][i].numpy()
        x = batch["x"][i].double().numpy()[m]
        u = (batch["v"][i] * batch["scale"][i]).double().numpy()[m]
        reading, lag = batch["time"][i, :, 0].numpy()[m], batch["time"][i, :, 1].double().numpy()[m]
        p = targets["field"][i, 0]
        h = 10 ** targets["h"][i] * float(batch["scale"][i])
        t = 10 ** targets["t"][i]
        for r in np.unique(reading):
            at = reading == r
            when = t - (10 ** lag[at][0] if r else 0.0)
            assert np.max(np.abs(u[at] - plap.self_similar(p, h, when, x[at]))) < 3e-3 * h
        exact = plap.front_constant(p) * h ** ((p - 2) / p) * t ** (1 / p)
        assert abs(targets["front"][i] - exact) < 0.01


def test_the_latest_reading_set_removes_the_earlier_readings_of_the_same_series():
    bank = make_bank(TESTS["series"], 6, 16, seed=16)
    rows = torch.arange(6)
    full, last = (observe(bank, TESTS[key], 6, torch.Generator().manual_seed(17), rows) for key in ("series", "latest"))
    latest = full["time"][..., 0] == 0
    assert torch.equal(last["mask"], full["mask"] & latest) and (full["readings"] > 1).all() and (last["readings"] == 1).all()
    u = lambda b: b["v"] * b["scale"][:, None]
    assert torch.allclose(u(last)[last["mask"]], u(full)[last["mask"]]) and torch.equal(last["x"], full["x"])
    assert torch.equal(last["targets"]["t"], full["targets"]["t"]) and not last["time"][..., :3].any()


def test_sensor_faults_corrupt_only_their_sensors_and_report_their_size():
    bank = make_bank(TESTS["series"], 8, 16, seed=18)
    rows = torch.arange(8).repeat(4)
    clean = replace(TESTS["faults"], clean=1.0, single=0.0)
    for name in ("offset", "stuck", "position", "lag"):
        s = replace(clean, faults=((name, 1.0),))
        batch = observe(bank, s, 32, torch.Generator().manual_seed(19), rows)
        healthy = observe(bank, replace(s, faulty=0.0), 32, torch.Generator().manual_seed(19), rows)
        t = batch["targets"]
        label, size, slot = t["fault"], t["fault_size"], batch["time"][..., 3].long()
        bad = (label.gather(1, slot) > 0) & batch["mask"]
        u, ok = (b["v"] * b["scale"][:, None] for b in (batch, healthy))
        able = batch["readings"] >= data.LEAST.get(name, 1)
        assert ((label > 0).sum(1) >= 1)[able].all() and ((label > 0).sum(1) <= 0.34 * (label >= 0).sum(1) + 1).all()
        assert torch.allclose(u[~bad & batch["mask"]], ok[~bad & batch["mask"]], atol=1e-6) and (bad.sum() > 0)
        h = (10 ** t["h"] * batch["scale"])[:, None].expand_as(u)
        if name == "offset":
            shift = (u - ok) / h
            assert torch.allclose(shift[bad], size.gather(1, slot)[bad].float(), atol=1e-4)
        if name == "stuck":
            for b, k in bad.nonzero()[:50].tolist():
                same = bad[b] & (slot[b] == slot[b, k])
                assert torch.allclose(u[b, same][:2], u[b, same][:1].expand(2), atol=1e-6)
        if name in ("position", "lag"):
            assert ((u - ok)[bad].abs() > 1e-6).any() and torch.isfinite(size.gather(1, slot)[bad]).all()
    removed = observe(bank, replace(clean, oracle=True), 32, torch.Generator().manual_seed(20), rows)
    full = observe(bank, clean, 32, torch.Generator().manual_seed(20), rows)
    gone = full["targets"]["fault"].gather(1, full["time"][..., 3].long()) > 0
    assert torch.equal(removed["mask"], full["mask"] & ~gone) and not (removed["targets"]["fault"] > 0).any()


def test_single_readings_get_only_faults_a_single_reading_can_show():
    bank = make_bank(TESTS["series"], 8, 16, seed=21)
    s = replace(TESTS["faults"], single=1.0)
    batch = observe(bank, s, 64, torch.Generator().manual_seed(22))
    families = batch["faults"][batch["targets"]["fault"] > 0]
    assert families.numel() and not torch.isin(families, torch.tensor([data.FAULT_FAMILIES.index(n) for n in data.LEAST])).any()
    plain = observe(bank, data.SERIES_SET, 16, torch.Generator().manual_seed(23))
    quiet = observe(bank, replace(data.SERIES_SET, faults=data.TRAIN_FAULTS), 16, torch.Generator().manual_seed(23))
    assert torch.equal(plain["v"], quiet["v"]) and (quiet["targets"]["fault"] <= 0).all()


def test_faults_are_visible_only_where_they_change_a_reading_beyond_storage_resolution():
    bank = make_bank(TESTS["series"], 8, 16, seed=24)
    rows = torch.arange(8).repeat(8)
    s = TESTS["faults"]
    batch = observe(bank, s, 64, torch.Generator().manual_seed(25), rows)
    healthy = observe(bank, replace(s, faulty=0.0), 64, torch.Generator().manual_seed(25), rows)
    label, visible, slot = batch["targets"]["fault"], batch["visible"], batch["time"][..., 3].long()
    assert not (visible & (label <= 0)).any() and not healthy["visible"].any()
    u = lambda b: (b["v"] * b["scale"][:, None]).double()
    steps = torch.where(batch["mask"], (u(batch) - u(healthy)).abs() / bank.h[rows, None] * data.LEVELS, 0.0)
    largest = torch.zeros(label.shape, dtype=torch.float64).scatter_reduce(1, slot, steps, "amax")
    hidden = (label > 0) & ~visible
    assert (largest[visible] > 1.5).all() and (largest[hidden] < 2.5).all() and hidden.any() and visible.any()
    assert torch.equal(torch.cat([part["visible"] for part in split(batch, s, 2)]), visible)


def reported(batch: dict) -> torch.Tensor:
    return (batch["v"] * batch["scale"][:, None]).double()


def test_shared_errors_occur_only_when_enabled_and_stay_within_their_ranges():
    bank = make_bank(TESTS["series"], 8, 16, seed=40)
    rows = torch.arange(256) % bank.h.shape[0]
    s = TESTS["shared"]
    batch = observe(bank, s, 256, torch.Generator().manual_seed(41), rows)
    plain = observe(bank, replace(s, common=0.0), 256, torch.Generator().manual_seed(41), rows)
    assert "shared" not in plain and "shared" not in observe(bank, TESTS["series"], 8, torch.Generator().manual_seed(1))
    on, mask, h = batch["shared"], batch["mask"], bank.h[rows, None]
    assert torch.equal(batch["x"], plain["x"]) and torch.equal(mask, plain["mask"]) and on.shape == (256, 5)
    assert not on[batch["readings"] == 1, 2:4].any() and abs(float(on[:, 0].double().mean()) - 0.5) < 0.1
    shift = torch.where(mask, (reported(batch) - reported(plain)) / h, 0.0)
    only = lambda k: (on.sum(1) == 1) & on[:, k]
    spread = lambda value, keep: (torch.where(keep, value, -9.0).amax(1), torch.where(keep, value, 9.0).amin(1))
    for k, (lo, hi) in ((0, s.offset), (2, s.offset)):
        rest = 1 - batch["time"][..., 2].double() if k == 2 else torch.ones_like(shift)
        size = shift[:, 0] / rest[:, 0]
        assert only(k).sum() >= 4 and ((size.abs() >= lo * 0.999) & (size.abs() <= hi * 1.001))[only(k)].all()
        assert torch.allclose(shift[only(k)], (size[:, None] * rest * mask)[only(k)], atol=1e-5)
    big = mask & (reported(plain).abs() > 0.01 * h)
    top, low = spread(torch.log10(reported(batch) / reported(plain)), big)
    assert only(1).sum() >= 4 and (top - low < 1e-4)[only(1)].all()
    assert ((top.abs() >= s.gain[0] * 0.99) & (top.abs() <= s.gain[1] * 1.01))[only(1)].all()
    level = torch.where(mask & (shift != 0), reported(batch) / h, math.nan)
    assert only(4).sum() >= 4 and (level.nan_to_num(0) <= s.censor[1] + 1e-6)[only(4)].all()
    assert (torch.nan_to_num(level.amax(1) - level.nan_to_num(9).amin(1), 0) < 1e-6)[only(4)].all()


def test_censored_values_are_reported_at_the_chosen_level():
    u = torch.linspace(-0.1, 1.0, 12, dtype=torch.float64)[None].repeat(3, 1)
    on = torch.zeros(3, 5, dtype=torch.bool)
    on[:, 4] = True
    errors = {"on": on, "value": torch.full((3, 5), 0.25, dtype=torch.float64),
              "level": torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)}
    out = data.apply_shared(2 * u, errors, torch.full((3,), 2.0, dtype=torch.float64))
    below = u < 0.25
    assert torch.equal(out[~below], 2 * u[~below]) and torch.allclose(out[below], (0.5 * errors["level"][:, None]).expand(3, 12)[below])
    bank = make_bank(TESTS["series"], 8, 16, seed=42)
    rows = torch.arange(128) % bank.h.shape[0]
    s = TESTS["censored_out"]
    batch = observe(bank, s, 128, torch.Generator().manual_seed(43), rows)
    plain = observe(bank, replace(s, common=0.0), 128, torch.Generator().manual_seed(43), rows)
    h, mask = bank.h[rows, None], batch["mask"]
    hit = mask & ((reported(batch) - reported(plain)).abs() > 1e-6 * h)
    level = torch.where(hit, reported(batch) / h, math.nan)
    first = level.nan_to_num(-1).amax(1)
    assert batch["shared"][:, 4].all() and not batch["shared"][:, :4].any() and hit.any()
    assert (level.nan_to_num(-1).amax(1) - level.nan_to_num(9).amin(1) < 1e-6)[hit.any(1)].all()
    assert ((first == 0) | ((first >= 0.025 - 1e-6) & (first <= 0.2 + 1e-6)))[hit.any(1)].all()
    truth = torch.where(hit, reported(plain) / h, -9.0).amax(1)
    assert (truth < 0.2)[hit.any(1)].all() and (first[hit.any(1)] == 0).any() and (first > 0).any()


def test_a_clock_rate_error_changes_only_the_gap_column():
    bank = make_bank(TESTS["series"], 8, 16, seed=44)
    rows = torch.arange(64) % bank.h.shape[0]
    s = TESTS["clock_out"]
    batch = observe(bank, s, 64, torch.Generator().manual_seed(45), rows)
    plain = observe(bank, replace(s, common=0.0), 64, torch.Generator().manual_seed(45), rows)
    for key in ("x", "v", "mask", "scale"):
        assert torch.equal(batch[key], plain[key]), key
    time, base = batch["time"].double(), plain["time"].double()
    assert torch.equal(time[..., [0, 2, 3]], base[..., [0, 2, 3]])
    later = batch["mask"] & (time[..., 0] > 0)
    rate = 10 ** torch.where(later, time[..., 1] - base[..., 1], -9.0).amax(1) - 1
    flagged = batch["shared"][:, 3]
    assert torch.equal(flagged, batch["readings"] > 1) and not batch["shared"][:, [0, 1, 2, 4]].any()
    assert ((rate.abs() > 0.2 - 1e-4) & (rate.abs() < 0.5 + 1e-4))[flagged].all() and (rate < 0).any() and (rate > 0).any()
    assert torch.allclose(time[..., 1][later], (base[..., 1] + torch.log10(1 + rate)[:, None])[later], atol=1e-5)
    assert torch.equal(time[~later], base[~later])


def fault_pair(name: str, seed: int, **change) -> tuple:
    bank = make_bank(TESTS["series"], 8, 16, seed=seed)
    rows = torch.arange(64) % bank.h.shape[0]
    s = replace(TESTS["faults"], clean=1.0, single=0.0, faults=((name, 1.0),), **change)
    batch = observe(bank, s, 64, torch.Generator().manual_seed(seed + 1), rows)
    healthy = observe(bank, replace(s, faulty=0.0), 64, torch.Generator().manual_seed(seed + 1), rows)
    slot = batch["time"][..., 3].long()
    bad = (batch["targets"]["fault"].gather(1, slot) > 0) & batch["mask"]
    return batch, healthy, bad, slot, bank.h[rows, None]


def test_a_calibration_step_shifts_its_sensor_from_a_later_reading_onward():
    batch, healthy, bad, slot, h = fault_pair("step", 46)
    shift = (reported(batch) - reported(healthy)) / h
    size = batch["targets"]["fault_size"].gather(1, slot).double()
    assert data.FAULT_CLASSES.index("step") == data.FAULT_UNKNOWN - 1 and "step" in data.SIZED
    assert torch.equal(bad, (batch["targets"]["fault"].gather(1, slot) == data.FAULT_CLASSES.index("step")) & batch["mask"])
    stepped = bad & ((shift - size).abs() < 1e-5)
    assert (stepped | (shift.abs() < 1e-5))[bad].all() and bad.any()
    reading = batch["time"][..., 0].long()
    partial = 0
    for b, k in bad.nonzero()[:60].tolist():
        own = bad[b] & (slot[b] == slot[b, k])
        moved, order = stepped[b, own], reading[b, own]
        assert moved[order.argmin()] and not moved[order.argmax()] and torch.equal(moved, order <= order[moved].max())
        partial += int(moved.sum() < len(moved) - 1)
    assert partial > 0 and ((size[bad].abs() >= 0.005 - 1e-6) & (size[bad].abs() <= 0.2 + 1e-6)).all()


def test_a_stuck_sensor_freezes_from_a_random_reading_onward():
    batch, healthy, bad, slot, h = fault_pair("stuck", 48)
    u, ok, reading = reported(batch), reported(healthy), batch["time"][..., 0].long()
    tol = 1e-5 * h
    middle = 0
    for b, k in bad.nonzero()[:80].tolist():
        own = bad[b] & (slot[b] == slot[b, k])
        order = reading[b, own].argsort()
        value, truth, frozen = u[b, own][order], ok[b, own][order], u[b, own][order][0]
        fits = [m for m in range(2, len(value) + 1) if (value[:m] - frozen).abs().max() < tol[b]
                and (value[m:] - truth[m:]).abs().le(tol[b]).all()
                and (frozen.abs() < tol[b] or (frozen - truth[m - 1]).abs() < tol[b])]
        assert fits, (b, k)
        middle += int(len(value) not in fits)
    assert middle > 0


def test_the_default_crowd_reproduces_the_faulty_sensor_counts():
    bank = make_bank(TESTS["series"], 8, 16, seed=50)
    j = torch.arange(64) % bank.h.shape[0]
    s = replace(TESTS["faults"], faults=(("offset", 1.0),))
    drawn = data.series(bank, s, j, torch.full_like(j, bank.stored - 1), torch.full_like(j, 96), 128,
                        torch.Generator().manual_seed(51), 0.0)
    u, one = torch.zeros((64, 128), dtype=torch.float64), torch.ones(64, dtype=torch.float64)
    for crowd in (data.FAULT_SHARE, (0.4, 0.6)):
        scenario = s if crowd == data.FAULT_SHARE else replace(s, crowd=crowd)
        out = data.inject(drawn, u, u, None, None, one, 0 * one, scenario, torch.Generator().manual_seed(52), 1.0)
        replay = torch.Generator().manual_seed(52)
        chosen = data.uniform(64, replay, "cpu") < 1.0
        share = data.uniform(64, replay, "cpu")
        count = (out["fault"] > 0).sum(1)
        if crowd == data.FAULT_SHARE:
            expected = (data.FAULT_SHARE * share * drawn["sensors"]).round().clamp_min(1)
            assert chosen.all() and torch.equal(count, expected.long())
        else:
            ratio = count / drawn["sensors"]
            assert ((ratio >= 0.4 - 0.5 / drawn["sensors"]) & (ratio <= 0.6 + 0.5 / drawn["sensors"])).all()


def test_visibility_compares_the_final_reported_values(monkeypatch):
    bank = make_bank(TESTS["series"], 8, 16, seed=53)
    rows = torch.arange(64) % bank.h.shape[0]
    s = replace(TESTS["faults"], common=1.0, each=1.0, offset=(0.0, 0.0), gain=(0.0, 0.0), clock=(0.0, 0.0),
                censor=(0.3, 0.6))
    batch = observe(bank, s, 64, torch.Generator().manual_seed(54), rows)
    real, kept = data.inject, {}

    def honest(drawn, u, *args):
        out = real(drawn, u, *args)
        kept["broken"], kept["noisy"] = out["u"], u
        return out | {"u": u}

    monkeypatch.setattr(data, "inject", honest)
    healthy = observe(bank, s, 64, torch.Generator().manual_seed(54), rows)
    label, visible, slot, mask = batch["targets"]["fault"], batch["visible"], batch["time"][..., 3].long(), batch["mask"]
    steps = lambda a, b: torch.zeros(label.shape, dtype=torch.float64).scatter_reduce(
        1, slot, torch.where(mask, (a - b).abs() / bank.h[rows, None] * data.LEVELS, 0.0), "amax")
    final, early = steps(reported(batch), reported(healthy)), steps(kept["broken"], kept["noisy"])
    assert torch.equal(label, healthy["targets"]["fault"]) and not (visible & (label <= 0)).any()
    assert (final[visible] > 1.5).all() and (final[(label > 0) & ~visible] < 2.5).all()
    assert ((label > 0) & ~visible & (early > 3)).any()


def test_big_faults_exceed_the_trained_sizes_and_second_faults_keep_the_first_label(monkeypatch):
    bank = make_bank(TESTS["series"], 8, 16, seed=55)
    rows = torch.arange(128) % bank.h.shape[0]
    batch = observe(bank, TESTS["big_faults"], 128, torch.Generator().manual_seed(56), rows)
    label, size = batch["targets"]["fault"].long(), batch["targets"]["fault_size"].double()
    limits = {"offset": (0.2, 0.5), "drift": (0.2, 0.5), "step": (0.2, 0.5), "gain": (0.3, 0.6),
              "position": (0.05, 0.15), "noisy": (math.log10(0.2), math.log10(0.5)), "spikes": (0.3, 1.0)}
    for name, (lo, hi) in limits.items():
        own = label == data.FAULT_CLASSES.index(name)
        value = size[own] if name in ("noisy", "spikes") else size[own].abs()
        assert own.any() and ((value >= lo - 1e-5) & (value <= hi + 1e-5)).all(), name
    s, second = replace(TESTS["faults"], clean=1.0), data.FAULT_SECOND
    runs = {}
    for share in (0.0, second, 1.0):
        monkeypatch.setattr(data, "FAULT_SECOND", share)
        runs[share] = observe(bank, s, 128, torch.Generator().manual_seed(57), rows)
    base = runs[0.0]
    slot = base["time"][..., 3].long()
    faulty = base["targets"]["fault"] > 0
    for share, batch in runs.items():
        assert torch.equal(batch["targets"]["fault"], base["targets"]["fault"])
        assert torch.equal(batch["targets"]["fault_size"].nan_to_num(-7), base["targets"]["fault_size"].nan_to_num(-7))
        moved = torch.zeros(faulty.shape, dtype=torch.bool).scatter_reduce(
            1, slot, base["mask"] & ((reported(batch) - reported(base)).abs() > 1e-6 * bank.h[rows, None]), "amax")
        assert not (moved & ~faulty).any()
        if share == second:
            assert 0.03 < float(moved[faulty].double().mean()) < 0.25
        if share == 1.0:
            assert float(moved[faulty].double().mean()) > 0.6


def tier_pair(seed: int, **change) -> tuple:
    bank = make_bank(TESTS["series"], 8, 16, seed=seed)
    rows = torch.arange(256) % bank.h.shape[0]
    s = replace(TESTS["tiers"], **change)
    batch = observe(bank, s, 256, torch.Generator().manual_seed(seed + 1), rows)
    plain = observe(bank, replace(s, precision=(1.0, 1.0)), 256, torch.Generator().manual_seed(seed + 1), rows)
    return batch, plain


def test_expensive_sensors_scale_the_noise_and_rarely_fail_while_cheap_ones_fail_often():
    batch, plain = tier_pair(60)
    t, slot, mask = batch["targets"], batch["time"][..., 3].long(), batch["mask"]
    tier, fault = t["tier"].long(), t["fault"].long()
    h = (10 ** t["h"].double() * batch["scale"].double())[:, None]
    clean = interpolate(batch["profiles"].double(), batch["x"].double(), batch["time"][..., 0].long()) / h
    healthy = mask & (fault.gather(1, slot) == 0) & (tier.gather(1, slot) >= 0) & (batch["level"][:, None] > 0)
    deviation = lambda b: (reported(b) / h - clean)[healthy]
    expected = (10 ** t["multiplier"].double()).gather(1, slot)[healthy]
    assert torch.allclose(deviation(batch), expected * deviation(plain), rtol=1e-3, atol=2e-6)
    assert (expected == 1).any() and (expected < 0.3).any() and (deviation(plain).abs() > 1e-3).any()
    m = 10 ** t["multiplier"][(tier == 1) & t["multiplier"].isfinite()].double()
    assert ((m >= 0.01 * (1 - 1e-5)) & (m <= 0.3 * (1 + 1e-5))).all() and (t["multiplier"][tier == 0].nan_to_num(0) == 0).all()
    assert torch.equal(t["multiplier"].isnan() & (tier >= 0), (tier >= 0) & (batch["level"][:, None] == 0))
    assert torch.equal(tier >= 0, t["fault"] >= 0) and torch.equal(plain["targets"]["fault"], t["fault"])
    share = lambda k: float(((fault > 0) & (tier == k)).sum() / (tier == k).sum())
    assert 0.15 < share(0) < 0.3 and share(1) < 0.03
    expensive = (tier == 1).sum(1).double() / (tier >= 0).sum(1)
    assert (expensive == 0).double().mean() > 0.08 and (expensive == 1).double().mean() > 0.08
    assert ((expensive > 0) & (expensive < 1)).double().mean() > 0.5


def test_late_joining_sensors_read_from_a_later_reading_on_and_faults_respect_their_readings():
    batch, _ = tier_pair(62, faults=(("drift", 1.0), ("offset", 1.0)))
    mask, reading, slot = batch["mask"], batch["time"][..., 0].long(), batch["time"][..., 3].long()
    seen = torch.zeros((256, 128, data.SERIES), dtype=torch.bool).index_put_(
        (torch.arange(256)[:, None].expand_as(mask)[mask], slot[mask], reading[mask]), torch.tensor(True))
    count, real = seen.sum(2), batch["targets"]["tier"] >= 0
    missing = seen.any(1, keepdim=True) & ~seen
    assert torch.equal(seen[..., 0], real) and not (seen & torch.cummax(missing.int(), 2).values.bool()).any()
    series = real & (batch["readings"] > 1)[:, None]
    late = series & (count < batch["readings"][:, None])
    single = late & (count == 1)
    assert 0.15 < late.double().sum() / series.double().sum() < 0.3 and single.any() and (late.sum(1) <= real.sum(1) / 2).all()
    drift = batch["targets"]["fault"] == data.FAULT_CLASSES.index("drift")
    assert drift.any() and (count[drift] >= data.LEAST["drift"]).all() and (batch["targets"]["fault"][single] != 1).all()


def test_tier_labels_mix_regimes_and_wrong_labels_and_variants_share_everything_else():
    bank = make_bank(TESTS["series"], 8, 16, seed=64)
    rows = torch.arange(256) % bank.h.shape[0]
    runs = {key: observe(bank, TESTS[key], 256, torch.Generator().manual_seed(65), rows)
            for key in ("tiers", "unlabeled", "labeled", "mislabeled")}
    base = runs["tiers"]
    tier, real = base["targets"]["tier"].long(), base["targets"]["tier"] >= 0
    for key, batch in runs.items():
        for name in ("x", "v", "mask", "scale"):
            assert torch.equal(batch[name], base[name]), (key, name)
        assert torch.equal(batch["targets"]["tier"], base["targets"]["tier"])
        label = batch["labels"]
        assert torch.equal(data.slot_labels(batch["time"], batch["mask"])[real], label[real]) and not label[~real].any()
        tagged = (label.gather(1, batch["time"][..., 3].long()) > 0) & batch["mask"]
        assert torch.equal(batch["time"][..., 4:].sum(-1) > 0, tagged)
        given, wrong = real & (label > 0), real & (label > 0) & (label - 1 != tier)
        if key == "unlabeled":
            assert not given.any()
        if key == "labeled":
            assert torch.equal(given, real) and not wrong.any()
        if key == "mislabeled":
            assert torch.equal(given, real) and 0.4 < float(wrong.sum() / given.sum()) < 0.6
    label = base["labels"]
    known = (label > 0) & real
    per_row = known.sum(1).double() / real.sum(1)
    assert (per_row == 0).double().mean() > 0.15 and (per_row == 1).double().mean() > 0.2
    assert ((per_row > 0) & (per_row < 1)).double().mean() > 0.25
    unknown, wrong = float((~known & real).sum() / real.sum()), float((known & (label - 1 != tier)).sum() / real.sum())
    assert 0.35 < unknown < 0.55 and 0.08 < wrong < 0.2


def test_tier_settings_change_nothing_without_tiers_and_labels_enter_as_two_columns():
    bank = make_bank(TESTS["series"], 8, 16, seed=66)
    s = replace(TRAIN, tiers=0.0)
    other = replace(s, precision=(0.5, 0.6), cheap_faults=(0.9, 1.0), labels=(("all", 1.0),), joining=(0.5, 0.5),
                    joined=1.0)
    a, b = (observe(bank, scenario, 64, torch.Generator().manual_seed(67), stratified=True) for scenario in (s, other))
    torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    assert (a["targets"]["tier"] == -1).all() and a["targets"]["multiplier"].isnan().all() and "labels" not in a
    assert a["time"].shape[-1] == len(data.TIME) and not a["time"][..., 4:].any()
    x = torch.rand(2, 5, dtype=torch.float64)
    mask = torch.tensor([[True] * 5, [True, True, True, False, False]])
    label = torch.tensor([[0, 1, 2, 1, 0], [2, 2, 1, 1, 1]])
    time = data.inputs(x, x, mask, label=label)["time"]
    assert torch.equal(time[..., 4:], torch.stack([label == 1, label == 2], -1).float() * mask[..., None])
    assert torch.equal(data.slot_labels(time, mask), torch.tensor([[0, 1, 2, 1, 0], [2, 2, 1, 0, 0]]))
    blank = data.inputs(x, x, mask, time[..., :4])["time"]
    assert torch.equal(blank[..., :4], time[..., :4]) and not blank[..., 4:].any()


def test_given_sensors_fix_positions_tiers_labels_and_late_joiners():
    bank = make_bank(TESTS["series"], 2, 16, seed=68)
    s = replace(TESTS["tiers"], n=(32, 32), readings=(4, 4), single=0.0, dropout=0.0, clean=0.0)
    given = {"x": torch.zeros(6, 32, dtype=torch.float64), "tier": torch.full((6, 32), -1),
             "label": torch.zeros(6, 32, dtype=torch.long), "reads": torch.full((6, 32), 4),
             "multiplier": torch.ones(6, 32, dtype=torch.float64)}
    given["x"][:, :8] = torch.linspace(0.05, 0.9, 8)
    given["tier"][:, :8] = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    given["label"][:, :8] = torch.tensor([0, 1, 2, 0, 2, 1, 0, 2])
    given["multiplier"][:, 4:8] = 0.05
    given["reads"][:, 6], given["reads"][:, 7] = 2, 1
    batch = observe(bank, s, 6, torch.Generator().manual_seed(69), torch.arange(6) % 2, sensors=given)
    mask, slot, reading = batch["mask"], batch["time"][..., 3].long(), batch["time"][..., 0].long()
    assert int(slot[mask].max()) == 7 and (batch["readings"] == 4).all()
    assert torch.allclose(batch["x"][mask].double(), given["x"].gather(1, slot)[mask], atol=1e-7)
    t = batch["targets"]
    assert torch.equal(t["tier"][:, :8].long(), given["tier"][:, :8]) and (t["tier"][:, 8:] == -1).all()
    assert torch.equal(data.slot_labels(batch["time"], mask)[:, :8], given["label"][:, :8])
    assert torch.allclose(t["multiplier"][:, 4:8], torch.full((6, 4), math.log10(0.05)))
    assert set(reading[mask & (slot == 7)].tolist()) == {0} and set(reading[mask & (slot == 6)].tolist()) == {0, 1}
    assert set(reading[mask & (slot == 0)].tolist()) == {0, 1, 2, 3}


def test_series_readings_stay_within_the_stored_series_of_the_bank():
    bank = make_bank(TESTS["series"], 4, 32, seed=26)
    rows = torch.arange(4).repeat(4)
    batch = observe(bank, TESTS["long"], 16, torch.Generator().manual_seed(27), rows)
    first = data.decode(bank.u[rows, :16]).double() * bank.h[rows, None, None]
    gap = (batch["profiles"].double()[:, :, None] - first[:, None]).abs().amax(-1).amin(-1)
    assert (batch["readings"] <= 16).all() and (gap < 1e-6 * bank.h[rows, None]).all()


def test_series_readings_match_a_fresh_solve_at_their_times():
    bank = make_bank(TRAIN, 3, 32, seed=28)
    t = bank.t.double().numpy()
    order = np.argsort(t, 1)
    fresh = plap.solve_batch(data.problems(bank.field.double().numpy(), bank.h.double().numpy()),
                             np.take_along_axis(t, order, 1).tolist(), cells=data.CELLS)
    stored = np.take_along_axis(data.decode(bank.u).double().numpy(), order[..., None], 1)
    assert np.abs(fresh["u"] / bank.h.double().numpy()[:, None, None] - stored).max() < 1e-4


def test_jumps_are_marked_in_their_query_cell():
    scenario = replace(TRAIN, jumps=(0, 0, 1), kinds=(1, 0, 0), stored=1)
    bank = make_bank(scenario, 4, 1, seed=3)
    for field, marks in zip(bank.field.numpy(), bank.jumps.numpy()):
        steps = np.flatnonzero(np.abs(np.diff(field)) > 0.1) + 1
        assert marks.sum() == len(steps) == 2
        assert set(np.flatnonzero(marks)) == {int(s / len(field) * len(QUERY_X)) for s in steps}


def test_stratified_counts_are_uniform_and_fit_their_length_groups():
    lo, hi = TRAIN.n
    n = torch.cat([counts(TRAIN, 512, torch.Generator().manual_seed(s), "cpu", True) for s in range(200)])
    share = torch.bincount(n - lo, minlength=hi - lo + 1).double() / len(n)
    assert n.min() >= lo and n.max() <= hi and share.max() < 1.25 / (hi - lo + 1)
    bank = make_bank(TRAIN, 2, 16, seed=4)
    batch = observe(bank, TRAIN, 64, torch.Generator().manual_seed(5), stratified=True)
    groups = split(batch, TRAIN, 4)
    assert sum(int(g["mask"].sum()) for g in groups) == int(batch["mask"].sum())
    assert sum(g["x"].shape[0] for g in groups) == 64 and groups[-1]["x"].shape[1] == 128
    assert max(g["capacity"] for g in groups) - min(g["capacity"] for g in groups) <= 2 * 129
    big = observe(bank, TRAIN, 256, torch.Generator().manual_seed(6), stratified=True)
    for rows in torch.arange(256).view(64, 4).t():
        dealt = take_rows(big, rows)
        groups = split(dealt, TRAIN, 4)
        assert sum(int(g["mask"].sum()) for g in groups) == int(dealt["mask"].sum())
        assert all(int(g["mask"].sum()) + g["x"].shape[0] <= g["capacity"] for g in groups)


def test_stream_replaces_the_oldest_fields_with_fresh_ones():
    bank = make_bank(TRAIN, 4, 16, seed=6)
    stream = Stream(TRAIN, 16, (7,), threads=1, chunk=3)
    try:
        rows = wait(stream.poll, timeout=60)
    finally:
        stream.close()
    count, old = rows.h.shape[0], bank.h.clone()
    assert bank.replace(rows, 3) == (3 + count) % 4
    changed = [(3 + i) % 4 for i in range(count)]
    assert torch.equal(bank.h[changed], rows.h) and not torch.isin(rows.h, old).any() and rows.stored == 16


def test_parameters_rebuild_each_field_and_have_a_prior_density():
    rng = np.random.default_rng(0)
    draws = [data.draw_field(rng, TRAIN) for _ in range(300)]
    fields, thetas = np.stack([f for f, _, _ in draws]), np.stack([t for _, _, t in draws])
    assert np.array_equal(data.build_field(thetas), fields)
    assert np.isfinite(data.log_prior(thetas)).all()
    close = thetas[thetas[:, 0] == 2][0].copy()
    close[2] = close[1] + 3
    assert data.log_prior(close[None])[0] == -np.inf


def test_rejection_sampling_conditions_the_piece_density():
    scenario = replace(data.TRAIN, kinds=(1.0, 0.0, 0.0), jumps=(0.0, 1.0))
    theta = np.full((2, data.THETA), np.nan)
    theta[:, :2] = [1, 100]
    _, _, pieces = data.unpack(theta)
    lo, hi = scenario.p[0]
    pieces[:, 0, 0] = 0
    pieces[:, 0, 1] = [lo, (lo + hi) / 2]
    pieces[:, 1, :2] = [0, 10.0]
    edge, middle = data.log_prior(theta, scenario)
    width = hi - lo
    ratio = (width - 2 * data.JUMP) / (width - data.JUMP)
    np.testing.assert_allclose(np.exp(edge - middle), ratio, rtol=1e-10)


def test_piece_prior_respects_disjoint_support_and_inactive_jump_counts():
    s = replace(TRAIN, p=((2.3, 4.0), (9.0, 10.0)), kinds=(1.0, 0.0, 0.0), jumps=(1.0, 0.0))
    _, _, theta = data.draw_field(np.random.default_rng(3), s)
    trial = np.tile(theta, (4, 1))
    trial[1, 1 + data.MAX_JUMPS + 1] = 5.0
    trial[2:, 0] = [1, 0.5]
    lp = data.log_prior(trial, s)
    np.testing.assert_allclose(lp[0], -math.log(2.7))
    assert np.isneginf(lp[1:]).all()


def test_start_rejection_matches_sampled_pieces():
    rng = np.random.default_rng(1)
    n = 100_000
    kind = rng.choice(3, n, p=np.array(TRAIN.kinds) / sum(TRAIN.kinds))
    level = rng.uniform(*TRAIN.p[0], n)
    wave = np.clip(level + rng.uniform(0.3, 2.0, n) * np.sin(rng.uniform(0, 2 * np.pi, n)), *TRAIN.p[0])
    start = np.where(kind < 2, level, wave)
    for previous in (2.4, 7.0, 11.95):
        assert abs(np.mean(np.abs(start - previous) >= data.JUMP) - data._acceptance(np.array([previous]), TRAIN)[0]) < 4e-3


def test_fine_grid_fields_pair_with_the_standard_fields_and_keep_exact_values():
    fine = data.TESTS["fine"]
    coarse, exact = make_bank(data.TESTS["standard"], 3, 1, seed=8), make_bank(fine, 3, 1, seed=8)
    assert torch.equal(coarse.theta.nan_to_num(-1), exact.theta.nan_to_num(-1)) and exact.u.dtype == torch.float32
    assert exact.cells == 800 and coarse.u.dtype == torch.int16
    a, b = (observe(bank, fine, 3, torch.Generator().manual_seed(9), torch.arange(3)) for bank in (coarse, exact))
    assert torch.equal(a["x"], b["x"]) and (a["v"] * a["scale"][:, None] - b["v"] * b["scale"][:, None]).abs().max() < 2e-3
    assert torch.allclose(data.decode(torch.from_numpy(data.encode(np.array([0.0, 0.25, 1.0])))), torch.tensor([0.0, 0.25, 1.0]), atol=1e-5)


def supports(s) -> dict:
    return {"noise": {name for name, w in s.noises if w > 0}, "layout": {name for name, w in s.layouts if w > 0},
            "jumps": {k for k, w in enumerate(s.jumps) if w > 0}, "p": s.p, "h": s.h, "n": (s.n,), "sigma": (s.sigma,),
            "rate": (s.rate,), "waves": (s.waves,) if s.kinds[2] > 0 else (), "spacing": {s.spacing},
            "readings": ((1 if s.single > 0 else s.readings[0], s.readings[1]),), "window": (s.window,) if s.stored > 1 else (),
            "faults": {name for name, w in s.faults if w > 0},
            "layers": ((1 if s.mixed < 1 else s.layers[0], s.layers[1] if s.mixed > 0 else 1),),
            "extras": {name for name, w in s.extras or s.noises if w > 0} if s.mixed > 0 else set(),
            **{name: (getattr(s, name),) if s.common > 0 and getattr(s, name)[1] > 0 and (name != "clock" or s.stored > 1)
               else () for name in ("offset", "gain", "censor", "clock")},
            "crowd": (s.crowd,) if s.faulty > 0 and s.faults else (), "big": {s.big} if s.faulty > 0 and s.faults else set(),
            "precision": (s.precision,) if s.tiers > 0 else (), "cheap_faults": (s.cheap_faults,) if s.tiers > 0 else (),
            "laws": {name for name, w in s.laws if w > 0} or {"plap"}}


def disjoint(a, b) -> bool:
    if not a:
        return False
    if isinstance(a, set):
        return not a & b
    if a and isinstance(a[0][0], int):
        return all(x[1] < y[0] or y[1] < x[0] for x in a for y in b)
    return all(min(x[1], y[1]) <= max(x[0], y[0]) for x in a for y in b)


def test_held_out_sets_lie_outside_the_training_distribution():
    train = supports(TRAIN)
    train["laws"] |= supports(data.OTHERS)["laws"]
    assert not set(POOL) & set(CLASSES) and not set(NOVEL) & (set(POOL) | set(CLASSES)) and set(FAMILIES) <= set(data.NOISE)
    assert set(POOL) <= train["noise"] and not set(NOVEL) & train["noise"]
    for key, s in TESTS.items():
        own = supports(s)
        apart = {name for name in train if disjoint(own[name], train[name])}
        assert not own["noise"] & set(POOL), key
        if s.split == "trained":
            assert not apart and own["noise"] <= set(CLASSES) and own["layout"] <= train["layout"], key
            assert train["n"][0][0] <= s.n[0] <= s.n[1] <= train["n"][0][1] and s.sigma == TRAIN.sigma, key
        else:
            assert s.split == HELD and apart, key


def test_training_layouts_never_place_samples_like_the_held_out_layouts():
    gen = torch.Generator().manual_seed(10)
    n = torch.randint(16, 129, (20_000,), generator=gen)
    x = positions(TRAIN, n, 128, gen, "cpu").clamp(0.0, 1.0)
    valid = torch.arange(128)[None] < n[:, None]
    low, high = torch.where(valid, x, 2.0).amin(1), torch.where(valid, x, -1.0).amax(1)
    assert not ((low >= 0.15) & (high <= 0.85) & (high - low <= 0.35)).any()
    ordered = torch.where(valid, x, 2.0 + torch.arange(128)).sort(1).values
    assert (ordered.diff(dim=1) > 0).all()
    interior = positions(TESTS["interior"], n, 128, gen, "cpu")
    assert ((interior >= 0.15) & (interior <= 0.85)).all() and (interior.amax(1) - interior.amin(1) <= 0.35).all()
    repeated = positions(TESTS["repeated"], n, 128, gen, "cpu")
    assert (repeated[:, 0] == repeated[:, 1]).all()


def test_noise_families_have_their_stated_spread_and_class():
    rows, n = 256, 64
    x = torch.rand(rows, n, dtype=torch.float64, generator=torch.Generator().manual_seed(11))
    profile = 2.0 * (0.75 - 0.5 * torch.linspace(0, 1, data.CELLS + 1, dtype=torch.float64))[None].expand(rows, -1)
    h, clean = torch.full((rows,), 2.0, dtype=torch.float64), interpolate(profile, x)
    for name in FAMILIES:
        s = replace(TRAIN, noises=((name, 1.0),), clean=0.0, sigma=(1e-3, 1e-2), mixed=0.0)
        out = corrupt(profile, x, h, s, torch.Generator().manual_seed(12))
        z = (out["u"] - clean) / out["spread"]
        keep = (z.abs() < 8) if name == "outliers" else (clean < 0.9) if name == "saturated" else torch.ones_like(z, dtype=torch.bool)
        if name == "student":
            inner = np.mean([2 * stats.t.cdf(np.sqrt(dof / (dof - 2)), dof) - 1 for dof in range(3, 11)])
            assert abs(float((z.abs() < 1).double().mean()) - inner) < 0.015
        else:
            assert name == "cauchy" or abs(float(z[keep].var()) - 1) < 0.08, name
        assert (out["kind"] == data.label(name)).all() and (out["family"] == FAMILIES.index(name)).all()
        assert torch.allclose(out["level"] / h, out["sigma"].square().mean(1).sqrt())
    quiet = corrupt(profile, x, h, replace(TRAIN, clean=1.0), torch.Generator().manual_seed(13))
    assert torch.equal(quiet["u"], clean) and (quiet["kind"] == 0).all() and (quiet["sigma"] == 0).all()


def test_mixed_noise_adds_independent_families_with_root_sum_square_spread():
    rows, n = 512, 64
    x = torch.rand(rows, n, dtype=torch.float64, generator=torch.Generator().manual_seed(30))
    profile = 2.0 * (0.75 - 0.5 * torch.linspace(0, 1, data.CELLS + 1, dtype=torch.float64))[None].expand(rows, -1)
    h, clean = torch.full((rows,), 2.0, dtype=torch.float64), interpolate(profile, x)
    level = torch.where(torch.arange(rows) % 8 == 0, 0.0, 0.01).double()
    noisy = level > 0
    run = lambda s, *more: corrupt(more[0] if more else profile, x, h, s, torch.Generator().manual_seed(31), level,
                                   *more[1:])
    gauss = replace(TRAIN, noises=(("gauss", 1.0),), mixed=1.0, layers=(2, 3))
    out = run(gauss)
    layers, ratio = out["layers"], out["sigma"][:, 0] / 0.01
    z = ((out["u"] - clean) / out["spread"])[noisy]
    assert torch.equal(layers == 0, ~noisy) and ((layers == 2) | (layers == 3))[noisy].all()
    assert torch.equal(out["u"][~noisy], clean[~noisy]) and abs(float(z.var()) - 1) < 0.05
    assert (ratio[noisy] > 1.004).all() and (ratio <= layers.double().sqrt() + 1e-12).all()
    shaped = replace(gauss, noises=(("correlated", 1.0),), layers=(2, 2))
    base, both = run(replace(shaped, mixed=0.0)), run(shaped)
    a, b = (base["u"] - clean)[noisy], (both["u"] - base["u"])[noisy]
    r = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))
    assert "layers" not in base and (r.abs() < 0.999).all() and r.abs().median() < 0.5
    rounded = run(replace(gauss, noises=(("quantized", 1.0),), extras=(("gauss", 1.0), ("outliers", 1.0))))
    steps = ((rounded["u"] - rounded["u"][:, :1]) / h[:, None] / (np.sqrt(12) * 0.01))[noisy]
    assert (steps - steps.round()).abs().max() < 1e-6
    reading = (torch.arange(n) % 2)[None].expand(rows, -1)
    moved = run(replace(gauss, extras=(("jitter", 1.0),)), torch.stack([profile, 0.5 * profile], 1), reading)
    truth = interpolate(torch.stack([profile, 0.5 * profile], 1), x, reading)
    assert abs(float(((moved["u"] - truth) / moved["spread"])[noisy].var()) - 1) < 0.05
    bank = make_bank(TESTS["standard"], 4, 1, seed=32)
    plain, off, stack = (observe(bank, TESTS[key], 32, torch.Generator().manual_seed(33), torch.arange(4).repeat(8), **kw)
                         for key, kw in (("standard", {}), ("novel_mix", {"mixed": 0.0}), ("stack", {})))
    torch.testing.assert_close(off, plain, rtol=0, atol=0, equal_nan=True)
    assert "layers" not in off and torch.equal(stack["layers"] == 0, stack["targets"]["kind"] == 0)
    assert ((stack["layers"] == 0) | (stack["layers"] == 4) | (stack["layers"] == 5)).all()


def test_presence_targets_mark_every_noise_class_of_a_snapshot():
    rows, n = 256, 64
    x = torch.rand(rows, n, dtype=torch.float64, generator=torch.Generator().manual_seed(34))
    profile = 2.0 * (0.75 - 0.5 * torch.linspace(0, 1, data.CELLS + 1, dtype=torch.float64))[None].expand(rows, -1)
    h = torch.full((rows,), 2.0, dtype=torch.float64)
    level = torch.where(torch.arange(rows) % 8 == 0, 0.0, 0.01).double()
    noisy = level > 0
    quiet = torch.arange(len(CLASSES)) == 0
    gauss = replace(TRAIN, noises=(("gauss", 1.0),), mixed=1.0, layers=(2, 3))
    for noises, extras, expected in (("gauss", "student", ("gauss", "student")), ("gauss", "cauchy", ("gauss", "unknown")),
                                     ("gauss", "gauss", ("gauss",)), ("skewed", "outliers", ("unknown", "outliers"))):
        s = replace(gauss, noises=((noises, 1.0),), extras=((extras, 1.0),))
        present = corrupt(profile, x, h, s, torch.Generator().manual_seed(35), level)["present"]
        want = torch.isin(torch.arange(len(CLASSES)), torch.tensor([CLASSES.index(name) for name in expected]))
        assert (present[noisy] == want).all() and (present[~noisy] == quiet).all(), expected
    bank = make_bank(TESTS["standard"], 8, 1, seed=36)
    rows = torch.arange(128) % bank.h.shape[0]
    for key in ("standard", "mixed", "stack", "novel_mix"):
        batch = observe(bank, TESTS[key], 128, torch.Generator().manual_seed(37), rows)
        present, kind = batch["targets"]["present"] > 0.5, batch["targets"]["kind"].long()
        count = batch["layers"] if "layers" in batch else (kind > 0).long()
        assert present.gather(1, kind[:, None]).all() and torch.equal(present[:, 0], kind == 0) and (kind == 0).any()
        assert ((present.sum(1) >= 1) & (present.sum(1) <= count.clamp_min(1))).all(), key
        if key == "standard":
            assert (present.sum(1) == 1).all()
        else:
            assert (present.sum(1) >= 2).any() and not present[kind > 0, 0].any()
        if key == "novel_mix":
            assert present[kind > 0, data.UNKNOWN].all()


def test_shared_error_targets_follow_the_drawn_errors():
    bank = make_bank(TESTS["series"], 8, 16, seed=40)
    rows = torch.arange(256) % bank.h.shape[0]
    s = TESTS["shared"]
    batch = observe(bank, s, 256, torch.Generator().manual_seed(41), rows)
    plain = observe(bank, replace(s, common=0.0), 256, torch.Generator().manual_seed(41), rows)
    on, y, h = batch["targets"]["shared"], batch["targets"]["shared_size"].double(), bank.h[rows, None]
    assert torch.equal(on, batch["shared"].float()) and torch.equal(y.isnan(), ~batch["shared"])
    assert not plain["targets"]["shared"].any() and plain["targets"]["shared_size"].isnan().all()
    for k, (lo, hi) in enumerate((s.offset, s.gain, s.offset, (0.0, s.clock[1]))):
        size = y[:, k][on[:, k] > 0]
        assert size.numel() >= 4 and ((size.abs() >= lo * 0.999) & (size.abs() <= hi * 1.001)).all()
        assert (size < 0).any() and (size > 0).any()
    limit = 10 ** y[:, 4][on[:, 4] > 0]
    assert ((limit >= s.censor[0] * 0.999) & (limit <= s.censor[1] * 1.001)).all()
    alone = (on.sum(1) == 1) & (on[:, 0] > 0)
    shift = torch.where(batch["mask"], (reported(batch) - reported(plain)) / h, math.nan)
    assert alone.sum() >= 4 and torch.allclose(shift[:, 0][alone], y[alone, 0], atol=1e-5)
    clock = TESTS["clock_out"]
    timed = observe(bank, clock, 64, torch.Generator().manual_seed(45), rows[:64])
    base = observe(bank, replace(clock, common=0.0), 64, torch.Generator().manual_seed(45), rows[:64])
    later = timed["mask"] & (timed["time"][..., 0] > 0)
    rate = 10 ** torch.where(later, timed["time"][..., 1].double() - base["time"][..., 1].double(), -9.0).amax(1) - 1
    flagged = timed["targets"]["shared"][:, 3] > 0
    assert flagged.any() and torch.allclose(rate[flagged], timed["targets"]["shared_size"][flagged, 3].double(), atol=1e-4)
    single = observe(make_bank(TESTS["standard"], 8, 1, seed=46), replace(TESTS["standard"], common=1.0), 64,
                     torch.Generator().manual_seed(47))
    on = single["targets"]["shared"] > 0
    assert torch.equal(on, single["shared"]) and on.any() and not on[:, 2:4].any()
    assert torch.equal(single["targets"]["shared_size"].isnan(), ~on)
    parts = split(batch, s, 4)
    joined = lambda key: torch.cat([part["targets"][key] for part in parts]).nan_to_num(-9.0)
    assert all(torch.equal(joined(key), batch["targets"][key].nan_to_num(-9.0)) for key in ("present", "shared", "shared_size"))


def test_bank_key_depends_only_on_the_fields_that_shape_the_bank():
    base = bank_key(TRAIN, 64, 2, 0)
    shifted = replace(TRAIN, title="Other", n=(2, 3), layouts=(("grid", 1.0),), noises=(("gauss", 1.0),), sigma=(0.1, 0.2))
    assert bank_key(shifted, 64, 2, 0) == base and bank_key(replace(TRAIN, h=((1.0, 2.0),)), 64, 2, 0) != base
    assert bank_key(TESTS["cauchy"], 64, 1, 0) == bank_key(TESTS["standard"], 64, 1, 0) and data.PAIRED["cauchy"] == "standard"
    assert "readings" not in repr(TESTS["standard"]) and "window=(0.0005, 0.005)" in repr(TESTS["brief"])
    assert "tiers" not in repr(TESTS["faults"]) and "tiers=1.0" in repr(TESTS["tiers"]) and data.PAIRED["precise"] == "series"
    assert bank_key(TESTS["brief"], 64, 16, 0) != bank_key(TESTS["series"], 64, 16, 0) and data.PAIRED["latest"] == "series"


def test_a_training_step_copies_nothing_from_the_host(monkeypatch):
    from plap_inverse.model import Network, slot_values

    bank = make_bank(TRAIN, 4, 16, seed=14)
    net = Network(width=16, depth=1, heads=2, decoder=1, head="tiers")
    calls = []

    def watch(owner, name):
        original = getattr(owner, name)

        def call(*args, **kwargs):
            caller = __import__("sys")._getframe(1).f_code.co_filename
            if "plap_inverse" in caller:
                calls.append(f"{name} in {caller}")
            return original(*args, **kwargs)
        monkeypatch.setattr(owner, name, call)

    for name in ("tensor", "as_tensor", "from_numpy", "nonzero"):
        watch(torch, name)
    for name in ("item", "tolist", "cpu", "numpy", "nonzero", "__bool__", "__float__", "__int__"):
        watch(torch.Tensor, name)
    batch = observe(bank, TRAIN, 32, torch.Generator().manual_seed(15), stratified=True, facts=0.5)
    for part in split(batch, TRAIN, 2):
        t = part["targets"]
        out = net(part["x"], part["v"], part["mask"], part["scale"], slot_values(t["theta"], t["h"], t["t"]), part["time"],
                  facts=part["facts"])
        sum(net.losses(out, t).values()).backward()
    assert not calls


def test_blatant_laws_break_an_invariant_of_every_p_laplacian_far_above_the_noise():
    s = TESTS["bump"]
    bank = make_bank(s, 6, 1, seed=21)
    batch = observe(bank, s, bank.h.shape[0], torch.Generator().manual_seed(22), torch.arange(bank.h.shape[0]))
    assert (batch["targets"]["law"] == data.LAWS.index("bump")).all() and (batch["evidence"] >= data.BLATANT).all()
    s = TESTS["reversed"]
    bank = make_bank(s, 6, s.stored, seed=23)
    u = data.decode(bank.u)
    assert (u[:, -1] <= u[:, 0] + 1e-4).all() and (bank.strength > 0).all()
    plain = make_bank(TESTS["standard"], 6, 1, seed=24)
    x = torch.rand(6, 64, dtype=torch.float64, generator=torch.Generator().manual_seed(25))
    clean = data.interpolate(data.decode(plain.u[:, 0]).double(), x)
    assert (data.evidence(clean, x, torch.ones_like(x, dtype=torch.bool), torch.full((6,), 1e-3)) < 0.1).all()


def test_blatant_violations_break_an_invariant_by_half_of_h():
    s = replace(data.OTHERS, laws=(("violation", 1.0),))
    bank = make_bank(s, 6, 32, seed=26)
    assert (bank.law == data.LAWS.index("violation")).all() and (bank.strength >= data.BROKEN).all()
    assert data.LAW_CLASS[data.LAWS.index("violation")] == data.PHYSICS.index("violation")
    assert all(data.LAW_CLASS[data.LAWS.index(name)] == -100 for name in ("bump", "reversed", "transport", "growth"))


def test_stated_facts_are_true_and_leave_the_world_unchanged_outside_the_reference_world(monkeypatch):
    bank, others = make_bank(TRAIN, 24, 16, seed=30), make_bank(data.OTHERS, 12, 16, seed=31)
    world = dict(faulty=1.0, mixed=1.0, common=1.0, tiers=1.0, others=others, physics=0.5)
    draw = lambda **kw: observe(bank, TRAIN, 1024, torch.Generator().manual_seed(32), **world, **kw)
    monkeypatch.setattr(data, "FACT_MODES", (("all", 1.0),))
    told, plain = draw(facts=1.0), draw()
    assert told["stated"].all() and not plain["stated"].any() and not plain["facts"].any()
    truth, columns = data.truths(told), told["facts"].bool()
    base = {name: torch.tensor([False]) for name in data.CLAIMS} | {name: torch.tensor([0]) for name in data.FACT_CHOICES}
    base |= {name: torch.tensor([0.0]) for name in data.FACT_VALUES}
    column = lambda group, value: int(data.fact_inputs(base | {group: torch.tensor([value])},
                                                       torch.tensor([[name == group for name in data.FACTS]]))[0].argmax())
    for name in data.CLAIMS:
        assert torch.equal(columns[:, column(name, False)], ~truth[name])
    some = columns[:, column("jumps", data.SOME)]
    exact = columns[:, [column("jumps", k) for k in range(1, data.MAX_JUMPS + 1)]].any(1)
    assert torch.equal(some | exact, truth["jumps"] > 0) and some.any() and exact.any()
    unstated = data.truths(plain)
    for name in ("healthy", "calibrated", "equal", "law", "flat"):
        assert abs(truth[name].float().mean() - unstated[name].float().mean()) < 0.05
    assert (truth["family"] == data.OTHER).any() and abs((truth["family"] == 0).float().mean() - (unstated["family"] == 0).float().mean()) < 0.05
    monkeypatch.undo()
    forced = data.truths(draw(facts=1.0, modes=data.REFERENCE_MODES))
    assert all(forced[name].all() for name in ("healthy", "calibrated", "equal", "law")) and (forced["family"] == 0).all()
    assert data.reference_stated(forced).any(1).all()


def test_training_restarts_reproduce_uninterrupted_profiles():
    fields = np.stack([
        np.repeat([4.0, 7.0], [60, 140]),
        np.full(data.CELLS, 5.0),
        np.repeat([3.5, 6.0], [100, 100]),
    ])
    heights = np.array([0.3, 5.0, 1.7])
    solved = data.solve_fields(fields, heights, threads=2)
    rows = np.array([2, 0])
    assert solved["ok"][rows].all()
    times = []
    for row in rows:
        grid = solved["grid"][row]
        start = solved["start"][row]
        times.append(np.array([start / 2, start, grid[-9], grid[-9], np.sqrt(grid[-9] * grid[-8]), grid[-1]]))
    items = data.problems(fields[rows], heights[rows])
    restarted = data.continued(solved, rows, items, times, data.CELLS, 2)
    direct = plap.solve_batch(items, np.asarray(times).tolist(), cells=data.CELLS, threads=2)
    assert restarted["ok"].all() and direct["ok"].all()
    difference = (restarted["u"] - direct["u"]) / heights[rows, None, None]
    np.testing.assert_allclose(difference, 0.0, atol=1e-5)


def test_late_training_snapshots_have_reached_the_boundary():
    field = np.repeat([10.11, 3.396, 3.992], [10, 155, 35])
    solved = data.solve_fields(field[None], np.array([0.05888416]), threads=2)
    assert solved["ok"][0]
    grid, fronts = solved["grid"][0], solved["fronts"][0]
    indices, hit = data.select(np.random.default_rng(1), data.TRAIN, grid, fronts, 2)
    assert np.all(grid[indices] >= hit)
    np.testing.assert_allclose(fronts[indices], 1.0, atol=1 / data.CELLS)


def test_complete_steady_profile_is_not_rejected_as_stalled():
    field = np.repeat([11.0, 3.0], [100, 100])
    h = 0.04
    times = data.time_grid(field[None], np.array([h]), np.zeros(1))[0]
    raw = plap.solve(field.tolist(), h, times.tolist(), cells=data.CELLS)
    _, steady = plap.steady_state(field.tolist(), h, raw["x"].tolist())
    assert steady[-2] > 0
    np.testing.assert_allclose(raw["u"][-1] / h, steady / h, atol=1e-8, rtol=0.0)
    assert data.solve_fields(field[None], np.array([h]), threads=2)["ok"][0]


def test_coarse_and_fine_evaluations_share_field_parameters():
    coarse, fine = [
        data.make_bank(data.TESTS[name], 1, 1, seed=72, threads=2) for name in ("standard", "fine")
    ]
    assert len(coarse.h) == len(fine.h) == 1
    torch.testing.assert_close(coarse.theta, fine.theta, equal_nan=True, atol=0, rtol=0)


def test_coarse_and_fine_evaluations_share_physical_time():
    coarse, fine = [
        data.make_bank(data.TESTS[name], 1, 1, seed=2, threads=2) for name in ("standard", "fine")
    ]
    assert len(coarse.h) == len(fine.h) == 1
    torch.testing.assert_close(coarse.theta, fine.theta, equal_nan=True, atol=0, rtol=0)
    torch.testing.assert_close(coarse.h, fine.h, atol=0, rtol=0)
    torch.testing.assert_close(coarse.t, fine.t, atol=0, rtol=1e-12)


def test_late_selection_respects_the_declared_time_window():
    scenario = replace(data.TRAIN, pre=0.0)
    solved = data.solve_fields(np.full((1, data.CELLS), 6.0), np.ones(1), threads=2)
    grid, fronts = solved["grid"][0], solved["fronts"][0]
    indices, hit = data.select(np.random.default_rng(42), scenario, grid, fronts, 4096)
    multiples = grid[indices] / hit
    assert scenario.late[0] <= multiples.min() <= multiples.max() <= scenario.late[1]


def test_small_positive_steady_tails_reach_the_boundary():
    fields = np.array([np.repeat([11.0, 2.5], 100), np.repeat([12.0, 2.3], 100)])
    h = np.array([0.04, 0.03])
    solved = data.solve_fields(fields, h, threads=2)
    assert solved["ok"].all()
    assert np.all(solved["fronts"][:, -1] == 1)
    for i, field in enumerate(fields):
        flux, _ = plap.steady_state(field.tolist(), h[i], [0, 1])
        last = flux ** (1 / (field[-1] - 1)) / (data.CELLS * h[i])
        np.testing.assert_allclose(solved["u"][i, -1, -2], last, rtol=1e-4, atol=0)


def test_intermediate_readings_preserve_the_exact_front_up_to_the_jump():
    field = np.repeat([10.0, 3.0], 100)
    solved = data.solve_fields(field[None], np.array([0.05]), threads=2)
    grid, fronts = solved["grid"][0], solved["fronts"][0]
    rng = np.random.default_rng(1)
    picked, hit = data.select(rng, TRAIN, grid, fronts, 1)
    times = data.series_times(rng, TRAIN, grid[picked], hit).ravel()
    raw = plap.solve(field, 0.05, times, cells=data.CELLS)
    values = data.series_front(grid, fronts, times, hit, raw["fronts"])
    before = times < raw["t_start"]
    assert before.any()
    np.testing.assert_allclose(values[before], 0.5 * (times[before] / raw["t_start"]) ** 0.1, atol=1e-10)
    assert np.all(np.diff(values) >= 0)
    np.testing.assert_array_equal(values == 1, times >= hit)


def test_arrival_and_front_agree_for_every_reading():
    bank = make_bank(TRAIN, 24, 32, seed=3, threads=2)
    assert len(bank.h) > 20
    assert torch.equal(bank.t >= bank.hit[:, None], bank.front == 1)
    positions = bank.front.gather(1, bank.t.argsort(dim=1))
    assert torch.all(positions.diff(dim=1) >= 0)
    assert (bank.t[:, 15::16] <= 30 * bank.hit[:, None]).all()


def test_arrival_with_a_small_steady_tail_agrees_across_grids():
    field = np.repeat([9.0, 2.3], [150, 50])
    coarse = data.solve_fields(field[None], np.array([0.06]), threads=2)
    assert coarse["ok"][0]
    grid, fronts = coarse["grid"][0], coarse["fronts"][0]
    refined = plap.solve(field.repeat(2), 0.06, grid, cells=400, rtol=1e-9, atol=1e-14)
    hit = data.hit_time(grid, fronts, np.argmax(fronts == 1))
    fine = refined["fronts"]
    reference = data.hit_time(grid, fine, np.argmax(fine == 1))
    np.testing.assert_allclose(hit, reference, rtol=0.02)


def test_steady_state_with_a_decreasing_exponent_at_the_wall():
    field = np.r_[np.full(190, 9.0), np.linspace(9.0, 5.0, 10)]
    result = data.solve_fields(field[None], np.array([0.04]), threads=2)
    assert result["ok"][0]
    assert result["fronts"][0, -1] == 1
    _, profile = plap.steady_state(field.tolist(), 0.04, np.linspace(0, 1, data.CELLS + 1))
    np.testing.assert_allclose(result["u"][0, -1], profile / 0.04, atol=1e-6)


def test_near_linear_front_cannot_retreat_across_the_first_change():
    field = np.repeat([2.05, 12.0], [185, 15])
    result = data.solve_fields(field[None], np.ones(1), threads=2)
    assert result["ok"][0]
    t = result["grid"][0]
    start = result["start"][0]
    before = t <= start
    fronts = result["fronts"][0]
    np.testing.assert_allclose(fronts[before], 0.925 * (t[before] / start) ** (1 / 2.05), atol=1e-12)
    assert np.all(fronts[~before] >= 0.925 - 1e-12)


def test_thin_final_layer_respects_the_minimum_travel_time():
    p, q, h = 11.6, 2.3, 20.0
    field = np.repeat([p, q], [190, 10])
    result = data.solve_fields(field[None], np.array([h]), threads=2)
    assert result["ok"][0]
    t1 = (0.95 / plap.front_constant(p)) ** p * h ** (2 - p)
    t2 = (0.05 / plap.front_constant(q)) ** q * h ** (2 - q)
    np.testing.assert_allclose(result["earliest"][0], t1 + t2, rtol=1e-12, atol=0)
    grid, fronts = result["grid"][0], result["fronts"][0]
    upper = 0.95 + 0.05 * (np.maximum(grid - t1, 0.0) / t2) ** (1 / q)
    assert np.all(fronts <= upper + 1e-12)
    _, hit = data.select(np.random.default_rng(42), TRAIN, grid, fronts, 2, earliest=result["earliest"][0])
    assert hit >= (t1 + t2) * (1 - 1e-12)
