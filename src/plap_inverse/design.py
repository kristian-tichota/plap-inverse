import argparse
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
import plap
import torch
from kit import write_json

from . import data
from .data import CELLS, FAULT_SIZES, QUERIES, QUERY_CELLS, QUERY_X, SERIES, TESTS, THETA, build_field, interpolate
from .evaluate import finite, predict
from .model import FIELD, Network, log_density, slot_values

TARGETS = ("all", "p(x)", "t")
TIERS = ("cheap", "expensive")
READINGS = SERIES
SAMPLES = 256
THREADS = 2
H_RANGE = (1e-4, 1e4)
CONDITIONS = tuple((stage, noise, labels) for stage in ("before", "after") for noise in ("low", "high")
                   for labels in ("known", "unknown"))
LEVELS = {"low": 0.003, "high": 0.03}
METHODS = ("search", "random", "grid", "widest")


@dataclass(frozen=True)
class Settings:
    """Budget, prices, tier specs and search sizes; the interval is in physical time."""

    budget: float = 8.0
    cheap: float = 1.0
    expensive: float = 4.0
    multiplier: float = 0.05
    cheap_faults: float = 0.2
    expensive_faults: float = 0.01
    target: str = "all"
    horizon: int = 4
    interval: float | None = None
    draws: int = 16
    cells: int = 24
    share: float = 0.5
    spacing: float | None = None
    replace: int = 4
    top: int = 4
    rounds: int = 6
    threshold: float = 2.0
    curves: bool = True
    seed: int = 0

    def __post_init__(self):
        if not 0 <= self.budget <= 1e6 or not 0 < self.cheap <= 1e6 or not 0 < self.expensive <= 1e6:
            raise ValueError("expected a budget of at least 0 and positive prices")
        if not 0 < self.multiplier <= 1 or not 0 <= self.cheap_faults <= 1 or not 0 <= self.expensive_faults <= 1:
            raise ValueError("expected a noise multiplier in (0, 1] and fault rates in [0, 1]")
        if self.target not in TARGETS or not 1 <= self.horizon <= 8 or not 2 <= self.draws <= 64:
            raise ValueError(f"expected a target among {TARGETS}, a horizon of 1 to 8 and 2 to 64 draws")
        if not 4 <= self.cells <= 64 or not 0 < self.share <= 1 or self.interval is not None and not self.interval > 0:
            raise ValueError("expected 4 to 64 cells, a budget share in (0, 1] and a positive interval")

    @classmethod
    def parse(cls, body: dict | None) -> "Settings":
        """Return settings from JSON values; unknown keys are ignored."""
        known = {f.name: f.default for f in fields(cls)}
        values = {}
        for key, value in (body or {}).items():
            if key not in known or value is None:
                continue
            kind = type(known[key])
            values[key] = kind(value) if kind in (bool, int, str) else float(value)
        return cls(**values)

    @property
    def gap(self) -> float:
        return 1.5 / self.cells if self.spacing is None else self.spacing

    def price(self, tier: int) -> float:
        return self.expensive if tier == 1 else self.cheap

    def faults(self, tier: torch.Tensor) -> torch.Tensor:
        return torch.where(tier == 1, self.expensive_faults, self.cheap_faults)


@dataclass(frozen=True)
class Item:
    """A purchase: a sensor, a pack of cheap sensors or an expensive replacement."""

    kind: str
    tier: int
    x: tuple[float, ...]
    price: float
    sensor: int = -1

    def json(self) -> dict:
        return {"kind": self.kind, "tier": TIERS[self.tier], "x": [round(v, 5) for v in self.x], "price": self.price,
                "sensor": None if self.sensor < 0 else self.sensor}

    @classmethod
    def parse(cls, value: dict, settings: Settings) -> "Item":
        """Return an item from its JSON form, priced by the settings."""
        kind, tier = str(value["kind"]), TIERS.index(value["tier"])
        x = tuple(float(v) for v in value["x"])
        if kind not in ("sensor", "pack", "replace") or not x or not all(0.0 <= v <= 1.0 for v in x):
            raise ValueError("expected a sensor, pack or replace item with positions in [0, 1]")
        sensor = value.get("sensor")
        return cls(kind, tier, x, settings.price(tier) * len(x), int(sensor) if kind == "replace" and sensor is not None else -1)


@dataclass
class World:
    """K draws of a truth with noise and faults shared across candidates."""

    profiles: torch.Tensor
    h: torch.Tensor
    t: torch.Tensor
    interval: float
    sigma: torch.Tensor
    field: torch.Tensor
    front: torch.Tensor
    theta: torch.Tensor | None
    multiplier: torch.Tensor
    faulty: torch.Tensor
    noise: dict

    @property
    def count(self) -> int:
        return self.h.shape[0]


def tokens(batch: dict) -> dict:
    """Return the first snapshot's samples with age before the latest reading, sensor and label."""
    mask = batch["mask"][0].cpu()
    columns = batch["time"][0].cpu()[mask].double()
    reading = columns[:, 0].round().long()
    label = (columns[:, 4] + 2 * columns[:, 5]).round().long() if columns.shape[1] > 5 else torch.zeros_like(reading)
    return {"x": batch["x"][0].cpu()[mask].double(), "u": batch["v"][0].cpu()[mask].double() * float(batch["scale"][0]),
            "age": torch.where(reading > 0, 10 ** columns[:, 1], 0.0), "sensor": columns[:, 3].round().long(),
            "label": label}


def along(values: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Interpolate values at the query points (K, Q) linearly at positions (K, n)."""
    position = (x * QUERIES - 0.5).clamp(0, QUERIES - 1)
    index = position.floor().clamp(max=QUERIES - 2).long()
    w = position - index
    return values.gather(1, index) * (1 - w) + values.gather(1, index + 1) * w


def log_uniform(u: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return 10 ** (math.log10(lo) + (math.log10(hi) - math.log10(lo)) * u)


def solve(fields: np.ndarray, h: np.ndarray, times: np.ndarray) -> dict:
    """Solve fields (K, cells) at their own times (K, T); failed rows have ok False."""
    order = [(f.tolist(), float(v)) for f, v in zip(fields, h)]
    out = plap.solve_batch(order, times.tolist(), cells=CELLS, threads=THREADS)
    return {"u": torch.from_numpy(np.nan_to_num(np.asarray(out["u"], dtype=np.float64))),
            "front": torch.from_numpy(np.minimum(np.nan_to_num(np.asarray(out["fronts"], dtype=np.float64)), 1.0)),
            "ok": torch.from_numpy(np.asarray(out["ok"], dtype=bool))}


def world(cells: np.ndarray, h: torch.Tensor, t: torch.Tensor, interval: float, horizon: int, sigma: torch.Tensor,
          theta: torch.Tensor | None, multiplier: torch.Tensor, faulty: torch.Tensor, slots: int, seed: int) -> World:
    """Solve each row over the horizon and draw shared noise; failed rows are dropped."""
    times = t.numpy()[:, None] + interval * np.arange(horizon + 1)[None]
    out = solve(cells, h.numpy(), times)
    ok = out["ok"]
    if not ok.any():
        raise ValueError("the solver failed on every draw")
    count, sensors = int(ok.sum()), multiplier.shape[1]
    gen = torch.Generator().manual_seed(seed)
    normal = lambda *shape: torch.randn(shape, generator=gen, dtype=torch.float64)
    uniform = lambda *shape: torch.rand(shape, generator=gen, dtype=torch.float64)
    noise = {"exist": normal(count, sensors, horizon), "fresh": normal(count, slots, horizon + 1),
             "extra": normal(count, slots, horizon + 1), "coin": uniform(count, slots), "kind": uniform(count, slots),
             "sign": uniform(count, slots), "mag": uniform(count, slots)}
    field = torch.from_numpy(cells[:, QUERY_CELLS]).double()
    return World(out["u"][ok], h[ok], t[ok], interval, sigma[ok], field[ok], out["front"][ok],
                 None if theta is None else theta[ok], multiplier[ok], faulty[ok], noise)


class Design:
    """A snapshot and its inputs with purchases, now or over the horizon."""

    def __init__(self, batch: dict, settings: Settings):
        self.settings = settings
        self.tokens = tok = tokens(batch)
        latest = tok["age"] == 0
        ids = tok["sensor"][latest]
        first = {int(s): i for i, s in reversed(list(enumerate(ids.tolist())))}
        index = torch.tensor(sorted(first.values()), dtype=torch.long)
        self.ids = ids[index]
        self.xs, self.us, self.labels = (tok[k][latest][index] for k in ("x", "u", "label"))
        self.next = int(tok["sensor"].max()) + 1 if tok["sensor"].numel() else 0
        ages = torch.unique(tok["age"][tok["age"] > 0])
        self.step = float(torch.diff(torch.cat([ages.new_zeros(1), ages])).median()) if ages.numel() else None

    def inputs(self, w: World, items: list[Item], horizon: bool, detail: bool = False):
        """Return K rows of inputs with the items placed now, up to the horizon."""
        s, tok = self.settings, self.tokens
        reach = w.profiles.shape[1] - 1 if horizon else 0
        rows, step = w.count, w.interval
        replaced = torch.tensor([it.sensor for it in items if it.kind == "replace"], dtype=torch.long)
        keep = ~torch.isin(tok["sensor"], replaced)
        parts = [(tok["x"][keep], tok["age"][keep], tok["sensor"][keep], tok["label"][keep], tok["u"][keep].expand(rows, -1))]
        if reach:
            live = ~torch.isin(self.ids, replaced)
            x = self.xs[live]
            at = x.expand(rows, -1)
            spread = 10 ** along(w.sigma, at) * w.h[:, None] * w.multiplier[:, live]
            shift = torch.where(w.faulty[:, live], self.us[live] - interpolate(w.profiles[:, 0], at), 0.0)
            for j in range(1, reach + 1):
                value = interpolate(w.profiles[:, j], at) + shift + spread * w.noise["exist"][:, live, j - 1]
                parts.append((x, torch.full_like(x, -j * step), self.ids[live], self.labels[live], value))
        new = [(v, it.tier) for it in items for v in it.x]
        if new:
            x = torch.tensor([v for v, _ in new], dtype=torch.float64)
            tier = torch.tensor([k for _, k in new])
            n = len(new)
            at = x.expand(rows, -1)
            spread = 10 ** along(w.sigma, at) * w.h[:, None]
            broken = w.noise["coin"][:, :n] < s.faults(tier)
            kind = (w.noise["kind"][:, :n] * 3).floor()
            sign = torch.where(w.noise["sign"][:, :n] < 0.5, -1.0, 1.0)
            mag = w.noise["mag"][:, :n]
            lo, hi = FAULT_SIZES["gain"]
            offset = sign * log_uniform(mag, *FAULT_SIZES["offset"]) * w.h[:, None]
            gain = 10 ** (sign * (lo + (hi - lo) * mag)) - 1
            loud = torch.maximum(log_uniform(mag, *FAULT_SIZES["noisy"]) * w.h[:, None], 3 * spread)
            scaled = spread * torch.where(tier == 1, s.multiplier, 1.0)
            ident = self.next + torch.arange(n)
            for r in range(reach + 1):
                clean = interpolate(w.profiles[:, r], at)
                value = clean + scaled * w.noise["fresh"][:, :n, r]
                value = value + torch.where(broken & (kind == 0), offset, 0.0) + torch.where(broken & (kind == 1), clean * gain, 0.0)
                value = value + torch.where(broken & (kind == 2), loud * w.noise["extra"][:, :n, r], 0.0)
                parts.append((x, torch.full_like(x, -r * step), ident, 1 + tier, value))
        x, age, sensor, label = (torch.cat([p[i] for p in parts]) for i in range(4))
        u = torch.cat([p[4] for p in parts], 1)
        kept, counts = torch.unique(age, return_counts=True)
        take = (torch.arange(len(kept)) < READINGS) & (counts.cumsum(0) <= SAMPLES)
        take[0] = True
        on = torch.isin(age, kept[take]).nonzero()[:, 0][:SAMPLES]
        x, age, sensor, label, u = x[on], age[on], sensor[on], label[on], u[:, on]
        gap = age - age.min()
        span = gap.max()
        reading = torch.searchsorted(kept[take], age)
        dense = torch.unique(sensor, return_inverse=True)[1]
        columns = torch.stack([reading.double(), torch.where(gap > 0, torch.log10(gap.clamp_min(1e-300)), 0.0),
                               gap / span if span > 0 else torch.zeros_like(gap), dense.double()], -1)
        n = x.shape[0]
        result = data.inputs(x.expand(rows, -1), u, torch.ones((rows, n), dtype=torch.bool), columns.expand(rows, -1, -1),
                             label.expand(rows, -1))
        if not detail:
            return result
        return result, {"x": x, "age": age, "u": u, "label": label, "new": sensor >= self.next}


def score(net: Network, inputs: dict, w: World, target: str, elapsed: torch.Tensor) -> torch.Tensor:
    """Return each row's log score of its truth: joint, mean p(x) or t."""
    device = net.query_x.device
    batch = {k: v.to(device) for k, v in inputs.items()}
    args = batch["x"], batch["v"], batch["mask"], batch["scale"]
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        if target == "all":
            memory = net.encode(*args, batch["time"])
            h = torch.log10(w.h) - torch.log10(inputs["scale"].double())
            values = slot_values(w.theta, h, torch.log10(elapsed)).float().to(device)
            result = net.log_q(memory.float(), batch["mask"], values)
        else:
            out = net(*args, time=batch["time"])
            result = (log_density(out["t"], net.axes["t"], torch.log10(elapsed).float().to(device)) if target == "t"
                      else log_density(out["field"], FIELD, w.field.float().to(device)).mean(-1))
    return result.float().cpu().nan_to_num(-1e3, posinf=1e3, neginf=-1e3).clamp(-1e3, 1e3)


def believe(net: Network, batch: dict, design: Design, settings: Settings) -> tuple[World, dict]:
    """Draw the network's truths, solve them over the horizon and simulate sensor health."""
    if net.joint is None:
        raise ValueError("the search needs a checkpoint with the joint head")
    device = net.query_x.device
    one = {k: batch[k][:1].to(device) for k in ("x", "v", "mask", "scale", "time")}
    _, pred = predict(net, one)
    gen = torch.Generator(device).manual_seed(settings.seed)
    with torch.no_grad():
        memory = net.encode(one["x"], one["v"], one["mask"], one["scale"], one["time"])
        values, _ = net.sample(memory, one["mask"], 2 * settings.draws, gen)
    values = values[0].double().cpu()
    scale = float(batch["scale"][0])
    h, t = 10 ** values[:, THETA] * scale, 10 ** values[:, THETA + 1]
    valid = ((h >= H_RANGE[0]) & (h <= H_RANGE[1]) & torch.isfinite(t) & (t > 0)).nonzero()[:, 0][:settings.draws]
    if len(valid) < 2:
        raise ValueError("fewer than two of the network's draws lie within the solver's range")
    theta = values[valid, :THETA]
    count = len(valid)
    interval = settings.interval or design.step or 0.1 * 10 ** float(pred["t"][0, 1])
    sigma = pred["sigma"][0, :, 1] if "sigma" in pred else pred["noise"][0, 1].expand(QUERIES)
    ids = design.ids
    coin = torch.Generator().manual_seed(settings.seed + 2)
    sensors = len(ids)
    if "tier" in pred:
        dear = torch.rand(count, sensors, generator=coin, dtype=torch.float64) < pred["tier"][0].double().cpu()[ids]
        multiplier = torch.where(dear, 10 ** pred["multiplier"][0].double().cpu()[ids, 1], 1.0)
    else:
        multiplier = torch.ones(count, sensors, dtype=torch.float64)
    risk = 1 - pred["fault"][0].double().cpu()[ids, 0] if "fault" in pred else torch.zeros(sensors, dtype=torch.float64)
    faulty = torch.rand(count, sensors, generator=coin, dtype=torch.float64) < risk
    fields = build_field(theta.numpy())
    slots = int(settings.budget // min(settings.cheap, settings.expensive)) + 8
    w = world(fields, h[valid], t[valid], interval, settings.horizon, sigma.double().cpu().expand(count, -1), theta,
              multiplier, faulty, min(slots, SAMPLES), settings.seed + 1)
    return w, pred


def apart(x: tuple[float, ...], taken: list[float], gap: float) -> bool:
    return all(abs(a - b) >= gap for a in x for b in taken)


class Search:
    """Network-scored sensor purchases under a budget, by rounds of gain per price."""

    def __init__(self, net: Network, batch: dict, settings: Settings, progress: Callable[[int, int, str], None] | None = None):
        self.net, self.settings, self.report = net, settings, progress or (lambda done, total, note: None)
        self.design = Design(batch, settings)
        self.world, self.pred = believe(net, batch, self.design, settings)
        self.done, self.total, self.evaluations = 0, 1, 0
        self.cache = {}

    def scores(self, items: list[Item], horizon: bool) -> torch.Tensor:
        key = (tuple(items), horizon)
        if key not in self.cache:
            w = self.world
            elapsed = w.t + (w.profiles.shape[1] - 1) * w.interval if horizon else w.t
            self.cache[key] = score(self.net, self.design.inputs(w, items, horizon), w, self.settings.target, elapsed)
            self.evaluations += 1
            self.done += 1
            self.report(self.done, max(self.total, self.done), "Scoring candidates.")
        return self.cache[key]

    def gain(self, base: list[Item], extra: list[Item], horizon: bool = True) -> tuple[float, float]:
        diff = self.scores(base + extra, horizon) - self.scores(base, horizon)
        return float(diff.mean()), float(diff.std() / math.sqrt(len(diff))) if len(diff) > 1 else math.inf

    def candidates(self) -> list[Item]:
        s, d = self.settings, self.design
        cells = [(c + 0.5) / s.cells for c in range(s.cells)]
        items = [Item("sensor", tier, (x,), s.price(tier)) for tier in (0, 1) for x in cells]
        if len(d.ids) and s.replace > 0:
            risk = 1 - self.pred["fault"][0].cpu()[d.ids, 0] if "fault" in self.pred else torch.zeros(len(d.ids))
            dear = self.pred["tier"][0].cpu()[d.ids] if "tier" in self.pred else torch.zeros(len(d.ids))
            order = sorted(range(len(d.ids)), key=lambda i: (-float(risk[i]), float(dear[i])))[:s.replace]
            items += [Item("replace", 1, (float(d.xs[i]),), s.expensive, int(d.ids[i])) for i in order]
        return items

    def packs(self, values: dict) -> list[Item]:
        s = self.settings
        cheap = sorted((it for it in values if it.kind == "sensor" and it.tier == 0), key=lambda it: -values[it][0])
        chosen = []
        for it in cheap:
            if values[it][0] > 0 and apart(it.x, chosen, 1.5 / s.cells):
                chosen.append(it.x[0])
        return [Item("pack", 0, tuple(sorted(chosen[:m])), m * s.cheap) for m in (2, 4, 8) if len(chosen) >= m]

    def greedy(self, good: list[Item], limit: float) -> tuple[list[Item], float]:
        """Return candidates in order of gain per price that fit the limit and the spacing."""
        picks, cost = [], 0.0
        for it in good:
            spots = [v for p in picks if p.kind != "replace" for v in p.x]
            if cost + it.price > limit + 1e-9 or it.kind != "replace" and not apart(it.x, spots, self.settings.gap):
                continue
            if it.kind == "replace" and any(p.sensor == it.sensor for p in picks):
                continue
            picks.append(it)
            cost += it.price
        return picks, cost

    def joint(self, bought: list[Item], picks: list[Item], fresh: dict) -> float:
        return fresh[picks[0]][0] if len(picks) == 1 else self.gain(bought, picks)[0]

    def run(self) -> dict:
        s, start = self.settings, time.perf_counter()
        pool = self.candidates()
        self.total = (len(pool) + 4) * (2 if s.curves else 1) + 2 * (s.top + 2) + 2
        values = {it: self.gain([], [it]) for it in pool}
        packs = self.packs(values)
        values |= {it: self.gain([], [it]) for it in packs}
        pool += packs
        alone = dict(values)
        now = {it: self.gain([], [it], False) for it in pool} if s.curves else {}
        noise = float(np.median([se for _, se in values.values()]))
        bought, rounds, when, remaining = [], [], {}, s.budget
        fresh = dict(values)
        for r in range(s.rounds):
            taken = [v for it in bought if it.kind != "replace" for v in it.x]
            gone = {it.sensor for it in bought if it.kind == "replace"}
            open_ = [it for it in pool if it.price <= remaining + 1e-9 and it not in bought and it.sensor not in gone
                     and (it.kind == "replace" or apart(it.x, taken, s.gap))]
            if r:
                ranked = sorted(open_, key=lambda it: -values[it][0] / it.price)[:s.top]
                fresh = {it: self.gain(bought, [it]) for it in ranked}
                values |= fresh
            good = sorted((it for it in open_ if it in fresh and fresh[it][0] > max(0.0, s.threshold * fresh[it][1])),
                          key=lambda it: -fresh[it][0] / it.price)
            if not good:
                break
            limit = max(s.share * remaining, good[0].price)
            picks, cost = self.greedy(good, limit)
            joint = self.joint(bought, picks, fresh)
            best = max(good, key=lambda it: fresh[it][0])
            if best not in picks:
                rival = picks if best.price <= limit + 1e-9 else self.greedy(good, best.price)[0]
                if fresh[best][0] > (joint if rival is picks else self.joint(bought, rival, fresh)):
                    picks, cost, joint = [best], best.price, fresh[best][0]
            rounds.append({"round": r, "items": [p.json() for p in picks], "gain": joint, "spent": cost})
            bought += picks
            when |= {p: r for p in picks}
            remaining -= cost
            if remaining + 1e-9 < min(s.cheap, s.expensive):
                break
        total, total_se = self.gain([], bought) if bought else (0.0, 0.0)
        instant = self.gain([], bought, False) if bought and s.curves else (None, None)
        self.report(self.total, self.total, "Done.")
        return self.result(pool, alone, values, now, bought, when, rounds, (total, total_se), instant, noise,
                           time.perf_counter() - start)

    def result(self, pool, alone, values, now, bought, when, rounds, total, instant, noise, seconds) -> dict:
        s, w = self.settings, self.world
        cells = [it for it in pool if it.kind == "sensor"]
        curve = lambda tier, source, k: [source[it][k] for it in cells if it.tier == tier] if source else None
        split = {name: sum(it.price for it in bought if it.tier == k) for k, name in enumerate(TIERS)}
        count = {name: sum(len(it.x) for it in bought if it.tier == k) for k, name in enumerate(TIERS)}
        purchases = [it.json() | {"gain": values[it][0], "se": values[it][1], "immediate": now[it][0] if it in now else None,
                                  "round": when[it]} for it in bought]
        extra = lambda kind: [it.json() | {"gain": alone[it][0], "se": alone[it][1]} for it in pool if it.kind == kind]
        return finite({
            "x": [it.x[0] for it in cells if it.tier == 0], "target": s.target, "budget": s.budget,
            "curves": {name: {"horizon": curve(k, alone, 0), "se": curve(k, alone, 1), "immediate": curve(k, now, 0)}
                       for k, name in enumerate(TIERS)},
            "purchases": purchases, "rounds": rounds, "packs": extra("pack"), "replacements": extra("replace"),
            "split": split, "sensors": count, "spent": sum(split.values()), "gain": total[0], "se": total[1],
            "immediate": instant[0], "immediate_se": instant[1], "noise": noise, "interval": w.interval,
            "horizon": s.horizon, "draws": w.count, "cells": s.cells, "evaluations": self.evaluations,
            "seconds": seconds, "settings": asdict(s),
        })


def search(net: Network, batch: dict, settings: Settings, progress: Callable[[int, int, str], None] | None = None) -> dict:
    """Return the suggested purchases, value curves per tier and the predicted gain."""
    start = time.perf_counter()
    found = Search(net, batch, settings, progress)
    return found.run() | {"seconds": time.perf_counter() - start}


def truth_world(batch: dict, design: Design, settings: Settings, truth: dict, interval: float, count: int, seed: int) -> World:
    """Return count noise draws of one known truth with its σ(x), tiers and faults."""
    cells = np.asarray(truth["cells"], dtype=float)[None].repeat(count, 0)
    rows = lambda v: torch.as_tensor(v, dtype=torch.float64).expand(count, *torch.as_tensor(v).shape).clone()
    ids = design.ids
    multiplier = rows(torch.as_tensor(truth["multiplier"], dtype=torch.float64)[ids])
    faulty = rows(torch.as_tensor(truth["faulty"], dtype=torch.float64)[ids]) > 0
    theta = rows(truth["theta"]) if truth.get("theta") is not None else None
    slots = int(settings.budget // min(settings.cheap, settings.expensive)) + 8
    return world(cells, rows(float(truth["h"])), rows(float(truth["t"])), interval, settings.horizon, rows(truth["sigma"]),
                 theta, multiplier, faulty, min(slots, SAMPLES), seed)


def outcome(net: Network, inputs: dict, w: World, elapsed: torch.Tensor, target: str) -> dict:
    """Return mean p(x) error behind the front, t error, coverage and log scores."""
    _, pred = predict(net, {k: v.to(net.query_x.device) for k, v in inputs.items()})
    field, t = pred["field"].double().cpu(), pred["t"].double().cpu()
    behind = torch.from_numpy(QUERY_X)[None] < w.front[:, -1:]
    behind = torch.where(behind.any(1, keepdim=True), behind, torch.ones_like(behind))
    error = (field[..., 1] - w.field).abs()
    inside = (field[..., 0] <= w.field) & (w.field <= field[..., 2])
    truth = torch.log10(elapsed)
    rows = lambda v: float(v.mean())
    result = {"field": rows((error * behind).sum(1) / behind.sum(1)), "cover": rows((inside & behind).sum(1) / behind.sum(1)),
              "t": rows((t[:, 1] - truth).abs()), "t_cover": rows(((t[:, 0] <= truth) & (truth <= t[:, 2])).double())}
    for name in TARGETS:
        if name != "all" or w.theta is not None:
            result["score" if name == target else f"score_{name}"] = rows(score(net, inputs, w, name, elapsed))
    return result


def realize(net: Network, batch: dict, settings: Settings, truth: dict, items: list[Item], interval: float,
            count: int = 4, seed: int = 7) -> dict:
    """Place items under the true field; return horizon outcomes without and with them."""
    design = Design(batch, settings)
    w = truth_world(batch, design, settings, truth, interval, count, seed)
    elapsed = w.t + settings.horizon * w.interval
    before = outcome(net, design.inputs(w, [], True), w, elapsed, settings.target)
    after = outcome(net, design.inputs(w, items, True), w, elapsed, settings.target)
    return {"without": before, "with": after, "change": {k: after[k] - before[k] for k in before if k in after},
            "front": float(w.front[0, -1]), "t": float(elapsed[0]), "interval": w.interval}


def random_items(settings: Settings, rng: np.random.Generator) -> list[Item]:
    """Spend the budget on sensors of random tiers at random cells."""
    items, left = [], settings.budget
    while left + 1e-9 >= min(settings.cheap, settings.expensive):
        tiers = [k for k in (0, 1) if settings.price(k) <= left + 1e-9]
        tier = int(rng.choice(tiers))
        items.append(Item("sensor", tier, ((rng.integers(settings.cells) + 0.5) / settings.cells,), settings.price(tier)))
        left -= settings.price(tier)
    return items


def grid_items(settings: Settings) -> list[Item]:
    """Spend the budget on cheap sensors on an even grid."""
    count = int(settings.budget // settings.cheap + 1e-9)
    return [Item("sensor", 0, ((i + 0.5) / count,), settings.cheap) for i in range(count)]


def widest_item(pred: dict, settings: Settings) -> list[Item]:
    """Return one sensor where the p(x) 90 % range is widest behind the front."""
    band = pred["field"][0].cpu()
    width = band[:, 2] - band[:, 0]
    behind = torch.from_numpy(QUERY_X) < float(pred["front"][0, 1])
    width = torch.where(behind, width, -1.0) if behind.any() else width
    x = float(QUERY_X[int(width.argmax())])
    tier = 1 if settings.expensive <= settings.budget + 1e-9 else 0
    return [Item("sensor", tier, (x,), settings.price(tier))] if settings.price(tier) <= settings.budget + 1e-9 else []


def case(condition: tuple, seed: int, settings: Settings, sensors: int = 8, readings: int = 4) -> tuple[dict, dict]:
    """Draw a tiered test snapshot for a condition; return it and its hidden truth."""
    stage, noise, labels = condition
    fields_ = replace(TESTS["tiers"], pre=1.0 if stage == "before" else 0.0, late=(1.0, 3.0))
    for attempt in range(8):
        bank = data.make_bank(fields_, 1, SERIES, seed=(seed, attempt), threads=THREADS)
        if bank.h.shape[0]:
            break
    else:
        raise RuntimeError("no field solved for the case")
    level = LEVELS[noise]
    observed = replace(TESTS["tiers"], n=(sensors * readings, sensors * readings), readings=(readings, readings), single=0.0,
                       dropout=0.0, clean=0.0, noises=(("gauss", 1.0),), sigma=(level, level), mixed=0.0, common=0.0,
                       labels=(("all" if labels == "known" else "none", 1.0),), wrong=(0.0, 0.0), joining=(0.0, 0.0),
                       expensive=(0.25, 0.25), precision=(settings.multiplier, settings.multiplier),
                       cheap_faults=(settings.cheap_faults, settings.cheap_faults),
                       expensive_faults=(settings.expensive_faults, settings.expensive_faults), layouts=(("uniform", 1.0),))
    batch = data.observe(bank, observed, 1, torch.Generator().manual_seed(seed), rows=torch.zeros(1, dtype=torch.long))
    return batch, truth_of(batch, bank.field[0].double().numpy(), float(bank.h[0]), float(bank.t[0, -1]),
                           bank.theta[0].double())


def truth_of(batch: dict, cells: np.ndarray, h: float, t: float, theta: torch.Tensor | None = None) -> dict:
    """Return the hidden truth of an observed snapshot for realize."""
    targets = batch["targets"]
    tier = targets["tier"][0].double()
    multiplier = torch.where((tier == 1) & targets["multiplier"][0].isfinite(), 10 ** targets["multiplier"][0].double(), 1.0)
    sigma = targets["sigma"][0].double()
    usable = theta is not None and bool(torch.isfinite(theta[0]))
    return {"cells": cells, "h": h, "t": t, "sigma": sigma, "multiplier": multiplier,
            "faulty": (targets["fault"][0] > 0).double(), "theta": theta.float() if usable else None}


def validate(net: Network, settings: Settings, count: int, budgets: tuple[float, ...], seed: int = 0,
             publish: Callable[..., None] | None = None) -> dict:
    """Search on hidden truths and compare realized gains with simple placements."""
    publish = publish or (lambda **_: None)
    rng = np.random.default_rng(seed)
    cases = []
    total = count * len(budgets)
    for i in range(count):
        condition = CONDITIONS[i % len(CONDITIONS)]
        batch, truth = case(condition, seed * 1000 + i, settings)
        _, pred = predict(net, {k: batch[k][:1].to(net.query_x.device) for k in ("x", "v", "mask", "scale", "time")})
        for budget in budgets:
            s = replace(settings, budget=budget, seed=seed * 1000 + i)
            found = search(net, batch, s)
            bought = [Item.parse(p, s) for p in found["purchases"]]
            plans = {"search": bought, "random": random_items(s, rng), "grid": grid_items(s), "widest": widest_item(pred, s)}
            realized = {name: realize(net, batch, s, truth, items, found["interval"]) for name, items in plans.items()}
            cases.append({"condition": dict(zip(("stage", "noise", "labels"), condition)), "budget": budget,
                          "predicted": found["gain"], "predicted_se": found["se"], "split": found["split"],
                          "purchases": found["purchases"], "seconds": found["seconds"],
                          "realized": {name: r["change"] | {"without": r["without"]} for name, r in realized.items()}})
            publish(status="running", done=len(cases), total=total, note=f"Case {len(cases)} of {total}.",
                    cases=cases, summary=summarize(cases, budgets))
    return {"cases": cases, "summary": summarize(cases, budgets)}


def summarize(cases: list[dict], budgets: tuple[float, ...]) -> dict:
    """Return mean realized changes per method and budget, and the expensive share by condition."""
    mean = lambda values: float(np.mean(values)) if values else None
    value = lambda r, key: r.get(key) if key in ("score", "field", "t") or r.get(key) is None else r["without"][key] + r[key]
    methods = {name: {format(b, "g"): {key: mean([value(c["realized"][name], key) for c in cases if c["budget"] == b
                                          and c["realized"][name].get(key) is not None])
                               for key in ("score", "field", "t", "cover", "t_cover")} for b in budgets} for name in METHODS}
    tiers = {}
    for key in ("stage", "noise", "labels"):
        for value in sorted({c["condition"][key] for c in cases}):
            for b in budgets:
                own = [c for c in cases if c["condition"][key] == value and c["budget"] == b]
                spent = [c["split"]["expensive"] / max(1e-9, c["split"]["cheap"] + c["split"]["expensive"])
                         for c in own if c["split"]["cheap"] + c["split"]["expensive"] > 0]
                tiers.setdefault(f"{key}: {value}", {})[format(b, "g")] = {"expensive": mean(spent), "cases": len(own),
                                                                    "bought": len(spent)}
    pairs = [(c["predicted"], c["realized"]["search"].get("score")) for c in cases]
    return {"methods": methods, "tiers": tiers, "scatter": [[p, r] for p, r in pairs if p is not None and r is not None]}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check network-scored sensor placement on hidden truths.")
    parser.add_argument("name")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--cases", type=int, default=8, help="snapshots, one per condition in turn")
    parser.add_argument("--budgets", default="4,12", help="budgets in units of the cheap price")
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--memory", type=float, default=2.0, help="GPU memory cap in GiB")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory * 2 ** 30 / total))
    root = Path(args.runs) / args.name
    report, started = root / "placement.json", time.time()
    settings = Settings(draws=args.draws, cells=args.cells, curves=False)
    budgets = tuple(float(b) for b in args.budgets.split(","))

    def publish(**values):
        write_json(report, finite({"started": started, "updated": time.time(), "settings": asdict(settings),
                                   "budgets": budgets} | values))

    publish(status="running", note="Loading the checkpoint.", done=0, total=args.cases * len(budgets))
    state = torch.load(root / "state.pt", map_location=device, weights_only=False)
    net = Network.load(state, device)
    out = validate(net, settings, args.cases, budgets, publish=publish)
    publish(status="finished", step=state["step"], note=f"Checkpoint of step {state['step']:,}", done=len(out["cases"]),
            total=len(out["cases"]), **out)


if __name__ == "__main__":
    main()
