import json
import math
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import plap
import torch
from kit import read_json, write_json
from kit.web import Call
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from . import data
from .data import (CLASSES, FAMILIES, FAULT_CLASSES, FAULT_FAMILIES, FAULT_POOL, FAULT_SIZES, FAULT_TITLES, LAYOUTS,
                   LEAST, NOISE_FLOOR, POOL, SERIES, SHARED, SHARED_TITLES, TESTS, TITLES, TRAIN, TRAIN_FAULTS,
                   TRAIN_LAYOUTS, TRAIN_NOISES)
from .design import Design, Item, Settings, outcome, search, truth_of, truth_world
from .evaluate import describe, predict
from .model import Network

STATIC = Path(__file__).parent / "static"
LIMIT = 1 << 20
REFERENCE = "reference.json"
ERRORS = (KeyError, TypeError, ValueError, RuntimeError, FileNotFoundError)
NOISES = {name: {"noises": ((name, 1.0),)} for name in FAMILIES} | {
    "dense": {"noises": (("outliers", 1.0),), "rate": TESTS["dense"].rate},
    "novel_mix": {"noises": TRAIN_NOISES, "mixed": 1.0, "layers": (2, 2), "extras": TESTS["novel_mix"].extras}}
NAMED = {"dense": ("Dense outliers, 15–30 %", "Held out"),
         "novel_mix": ("A trained family and an untrained one", "Mixed, held out")}
TRAINED_LAYOUTS = [name for name, _ in TRAIN_LAYOUTS]
DRAWS = 8
LABEL_REGIMES = {"unknown": (("none", 1.0),), "correct": (("all", 1.0),), "wrong": (("all", 1.0),)}
FLEXES = json.loads((STATIC / "flexes.json").read_text())
P_LIMITS = (2.05, 14.0)
SILENT = -4.25
PERCENT = ("offset", "drift", "clock", "censor")


def choices() -> dict:
    """Return the noise families, layouts, sensor faults and shared errors offered, with their role in training."""
    group = lambda name: "Trained" if name in CLASSES else "Trained as unknown" if name in POOL else "Held out"
    fault_group = lambda name: "Trained" if name in FAULT_CLASSES else "Trained as unknown" if name in FAULT_POOL else "Held out"
    noises = [{"key": key, "title": NAMED[key][0] if key in NAMED else TITLES[key],
               "group": NAMED[key][1] if key in NAMED else group(key)} for key in NOISES]
    layouts = [{"key": key, "title": title, "group": "Trained" if key in TRAINED_LAYOUTS else "Held out"}
               for key, title in LAYOUTS.items()]
    faults = [{"key": name, "title": FAULT_TITLES[name], "group": fault_group(name), "least": LEAST.get(name, 1),
               "sizes": FAULT_SIZES.get("offset" if name in ("drift", "step") else name)} for name in FAULT_FAMILIES[1:]]
    ranges = {"offset": TRAIN.offset, "gain": TRAIN.gain, "drift": TRAIN.offset, "clock": TRAIN.clock, "censor": TRAIN.censor}
    shared = [{"key": name, "title": SHARED_TITLES[name], "trained": ranges[name]} for name in SHARED]
    return {"noises": noises, "layouts": layouts, "faults": faults, "shared": shared,
            "classes": [TITLES[name] for name in CLASSES], "fault_classes": [FAULT_TITLES[name] for name in FAULT_CLASSES],
            "trained": {"n": TRAIN.n, "sigma": TRAIN.sigma, "readings": TRAIN.readings, "window": TRAIN.window,
                        "crowd": TRAIN.crowd, "series": SERIES, "precision": TRAIN.precision,
                        "cheap_faults": TRAIN.cheap_faults, "expensive_faults": TRAIN.expensive_faults},
            "design": asdict(Settings()),
            "facts": {"titles": data.FACT_TITLES, "families": [{"key": name, "title": TITLES[name]} for name in data.FACT_FAMILIES]
                      + [{"key": "other", "title": "Several sources or an unusual kind"}]}}


class Model:
    """Network from a run checkpoint, reloaded whenever the checkpoint file changes."""

    def __init__(self, path: Path, device: str):
        self.path, self.device = path, device
        self.stamp, self.net, self.step, self.curve, self.ranges = None, None, None, None, None
        self.lock = threading.Lock()

    def get(self) -> tuple[Network, int]:
        with self.lock:
            stamp = self.path.stat().st_mtime
            if stamp != self.stamp:
                state = torch.load(self.path, map_location=self.device)
                net = Network.load(state, self.device)
                x = torch.rand(1, 16, dtype=torch.float64)
                predict(net, {k: v.to(self.device) for k, v in data.inputs(x, x, torch.ones_like(x, dtype=torch.bool)).items()})
                self.net, self.step, self.stamp = net, state["step"], stamp
                calibration = state.get("calibration") or {}
                self.curve, self.ranges = calibration.get("curve"), calibration.get("range")
            return self.net, self.step


def simulate(cells: list[float], h: float) -> dict:
    """Solve one exponent field on a log time grid that extends past the hit where possible."""
    field = np.clip(np.asarray(cells, dtype=float), 2.05, 16.0)
    if field.shape != (data.CELLS,) or not 1e-4 <= h <= 1e4:
        raise ValueError(f"expected {data.CELLS} exponents and 1e-4 <= h <= 1e4")
    solved = data.solve_fields(field[None], np.array([h]), threads=1)
    if not solved["ok"][0]:
        grid = data.time_grid(field[None], np.array([h]), np.zeros(1))[0]
        out = plap.solve(field.tolist(), h, grid.tolist(), cells=data.CELLS)
        front = np.minimum.accumulate(out["fronts"][::-1])[::-1]
        data.constrain_front(field, h, grid, front)
        return {"t": grid.tolist(), "front": np.minimum(front, 1).tolist(),
                "u": np.round(out["u"] / h, 5).tolist(), "h": h, "hit": None}
    return {"t": solved["grid"][0].tolist(), "front": np.minimum(solved["fronts"][0], 1).tolist(),
            "u": np.round(solved["u"][0].astype(float), 5).tolist(), "h": h, "hit": data.solved_hit(solved, 0)}


def flex_cells(field: dict) -> list[float]:
    """Return the exponent at the cell centres of a flex field: linear between points, constant beyond them."""
    def value(x: float) -> float:
        points = field["segments"][sum(b <= x for b in field["breaks"])]
        if x <= points[0]["x"]:
            return points[0]["p"]
        if x >= points[-1]["x"]:
            return points[-1]["p"]
        a, b = next((points[i - 1], points[i]) for i in range(1, len(points)) if x <= points[i]["x"])
        return a["p"] + (b["p"] - a["p"]) * (x - a["x"]) / max(1e-9, b["x"] - a["x"])
    return [min(P_LIMITS[1], max(P_LIMITS[0], value((i + 0.5) / data.CELLS))) for i in range(data.CELLS)]


def flex_spec(flex: dict) -> dict:
    """Return the observation spec that the playground sends for a flex."""
    s = FLEXES["base"] | flex["settings"]
    cells = flex_cells(flex["field"])
    sim = simulate(cells, 10 ** s["h"])
    readings = int(s["readings"])
    shared = {k: s[f"shared.{k}"] / (100 if k in PERCENT else 1) for k in SHARED if s[f"shared.{k}.on"]}
    fault = {"type": s["faultType"], "share": s["faultShare"], "big": bool(s["faultBig"])} if s["faultType"] else None
    tiers = {"share": s["tierShare"], "multiplier": 10 ** s["tierNoise"], "labels": s["tierLabels"], "wrong": s["tierWrong"],
             "cheap": s["tierCheap"], "expensive": s["tierDear"]} if s["tiers"] else None
    return {"cells": cells, "h": sim["h"], "t": sim["t"][flex["index"]], "hit": sim["hit"], "layout": s["layout"],
            "n": int(s["count"]), "x": None, "readings": readings, "window": 10 ** s["window"], "spacing": s["spacing"],
            "fixed": readings == 1 or bool(s["fixed"]), "dropout": s["dropout"], "jitter": s["jitter"],
            "noise": s["noiseKind"], "level": 0 if s["noise"] <= SILENT + 1e-9 else 10 ** s["noise"],
            "layers": int(s["layers"]), "extra": s["extra"] or None, "shared": shared, "fault": fault, "seed": flex["seed"],
            "tiers": tiers}


def flex_cases(told: tuple[str, ...] = ()) -> dict[str, list[tuple[str, dict, dict]]]:
    """Return the observed flexes inside and beyond the training distribution with their truth, told the given facts."""
    cases = {"inside": [], "beyond": []}
    for flex in FLEXES["flexes"]:
        batch, truth = observe(flex_spec(flex) | {"facts": {name: True for name in told}})
        cases["beyond" if flex.get("beyond") else "inside"].append((flex["name"], batch, truth["targets"]))
    return cases


def validate(x: list[float], u: list[float]):
    if not 1 <= len(x) == len(u) <= 256 or not all(0.0 <= v <= 1.0 for v in x):
        raise ValueError("expected 1 to 256 samples with positions in [0, 1]")


def scenario(spec: dict) -> data.Scenario:
    """Return the training scenario narrowed to one observation spec: samples, readings, noise and faults."""
    n, readings, layers = int(spec["n"]), int(spec.get("readings", 1)), int(spec.get("layers", 1))
    level, window = max(0.0, float(spec["level"])), float(spec.get("window", 0.3))
    fault = spec.get("fault") or {}
    kind, share = fault.get("type"), float(fault.get("share", 0.25))
    if not 1 <= n <= 256 or not 1 <= readings <= SERIES or not 1 <= layers <= 3 or not 0 < window <= 10:
        raise ValueError(f"expected 1 to 256 samples, 1 to {SERIES} readings, 1 to 3 noise families and a window in (0, 10]")
    if not 0 <= float(spec.get("dropout", 0.0)) < 1 or not 0 <= float(spec.get("jitter", 0.0)) <= 1:
        raise ValueError("expected a dropout share in [0, 1) and a jitter in [0, 1]")
    if kind is not None and kind not in FAULT_FAMILIES[1:] or not 0 < share <= 1:
        raise ValueError("unknown sensor fault or share")
    s = replace(TRAIN, n=(n, n), layouts=((spec["layout"], 1.0),) if spec.get("layout") in LAYOUTS else TRAIN_LAYOUTS,
                sigma=(level or 1.0, level or 1.0), clean=0.0 if level > 0 else 1.0, common=0.0,
                readings=(readings, readings) if readings > 1 else (1, SERIES), single=0.0 if readings > 1 else 1.0,
                window=(window, window), spacing="log" if spec.get("spacing") == "log" else "linear",
                jitter=float(spec.get("jitter", 0.0)), fixed=1.0 if spec.get("fixed", True) else 0.0,
                dropout=float(spec.get("dropout", 0.0)), faults=((kind, 1.0),) if kind else (), faulty=1.0 if kind else 0.0,
                crowd=(share, share), big=bool(fault.get("big")), tiers=0.0, **({"mixed": 0.0} | NOISES[spec["noise"]]))
    s = tiered(spec.get("tiers"), s)
    if layers == 1:
        return s
    extra = spec.get("extra")
    if extra is not None and extra not in FAMILIES:
        raise ValueError("unknown extra noise family")
    return replace(s, mixed=1.0, layers=(layers, layers), extras=((extra, 1.0),) if extra else s.extras or TRAIN_NOISES)


def tiered(spec: dict | None, s: data.Scenario) -> data.Scenario:
    """Return the scenario with two tiers of fixed sensors, exact shares, multiplier and label regime."""
    if not spec:
        return s
    share, multiplier = float(spec.get("share", 0.25)), float(spec.get("multiplier", 0.05))
    cheap, dear, wrong = float(spec.get("cheap", 0.2)), float(spec.get("expensive", 0.01)), float(spec.get("wrong", 0.5))
    regime = spec.get("labels", "unknown")
    if not 0 <= share <= 1 or not 0 < multiplier <= 1 or not 0 <= cheap <= 1 or not 0 <= dear <= 1 or not 0 <= wrong <= 1:
        raise ValueError("expected shares and fault rates in [0, 1] and a noise multiplier in (0, 1]")
    if regime not in LABEL_REGIMES:
        raise ValueError(f"expected a label regime among {list(LABEL_REGIMES)}")
    faults = s.faults or (TRAIN_FAULTS if cheap or dear else ())
    return replace(s, tiers=1.0, fixed=1.0, expensive=(share, share), precision=(multiplier, multiplier),
                   labels=LABEL_REGIMES[regime], wrong=(wrong, wrong) if regime == "wrong" else (0.0, 0.0),
                   cheap_faults=(cheap, cheap), expensive_faults=(dear, dear), joining=(0.0, 0.0), faults=faults)


def bank(cells: np.ndarray, h: float, times: np.ndarray, solved: dict) -> data.Bank:
    """Solve one field at the reading times and store it as a one-row bank."""
    out = plap.solve(cells.tolist(), h, times.tolist(), cells=data.CELLS)
    u = data.encode(np.asarray(out["u"]) / h)
    hit = data.solved_hit(solved, 0)
    data.constrain_front(cells, h, times, out["fronts"])
    front = data.series_front(solved["grid"][0], solved["fronts"][0], times, hit, out["fronts"])
    return data.Bank(field=torch.tensor(cells[None], dtype=torch.float32), jumps=torch.zeros(1, data.QUERIES, dtype=torch.bool),
                     theta=torch.zeros(1, data.THETA), h=torch.tensor([h], dtype=torch.float64),
                     hit=torch.tensor([hit], dtype=torch.float64), t=torch.tensor(times[None]),
                     front=torch.tensor(front[None], dtype=torch.float32), u=torch.from_numpy(u[None]),
                     stored=SERIES)


def shared_errors(spec: dict, multi: bool, gen: torch.Generator) -> dict:
    """Return shared errors with exact sizes: offset and drift in h, gain in log10, clock rate, detection limit in h."""
    given = spec.get("shared") or {}
    values = [float(given.get(name) or 0.0) for name in SHARED]
    on = [v != 0.0 and (multi or name not in ("drift", "clock")) for v, name in zip(values, SHARED)]
    if values[-1] < 0:
        raise ValueError("the detection limit must not be negative")
    level = float(torch.randint(0, 3, (1,), generator=gen)) / 2
    return {"on": torch.tensor([on]), "value": torch.tensor([values], dtype=torch.float64), "level": torch.tensor([level])}


def actual(spec: dict, batch: dict, truth: dict) -> dict:
    """Return the true value of every fact group of an observed spec, one snapshot."""
    scale, kind = float(batch["scale"][0]), int(truth["kind"][0])
    faults, tier, given = truth.get("labels"), truth.get("tier"), truth.get("tiers")
    correct = True
    if given is not None and tier is not None:
        width = min(given.shape[1], tier.shape[0])
        label = given[0, :width].long()
        correct = bool(((label == 0) | (label - 1 == tier[:width].long())).all())
    single = 0 < kind < data.UNKNOWN and int(spec.get("layers", 1)) == 1
    return {"noise": int(kind != 0), "family": -1 if kind == 0 else kind - 1 if single else data.OTHER,
            "level": math.log10(max(float(truth["level"][0]), 1e-12) / scale), "healthy": faults is None or not bool((faults > 0).any()),
            "calibrated": not bool(truth["errors"]["on"].any()), "equal": tier is None or not bool((tier >= 0).any()),
            "labels": correct, "law": True, "flat": bool((spec.get("shape") or {}).get("flat", False)),
            "jumps": int((spec.get("shape") or {}).get("jumps", -1)), "h": math.log10(float(spec["h"]) / scale),
            "t": math.log10(float(spec["t"]))}


def stated_facts(spec: dict, real: dict) -> tuple[torch.Tensor, list[dict]]:
    """Return the fact columns of the facts a spec states and whether each statement is true."""
    given = {name: value for name, value in (spec.get("facts") or {}).items() if value is not None}
    family, jumps = given.get("family"), given.get("jumps")
    if family is not None and family not in (*data.FACT_FAMILIES, "other"):
        raise ValueError("unknown noise family for a stated fact")
    if given.get("noise", "none") not in ("none", "present") or jumps not in (None, "some", *range(data.MAX_JUMPS + 1)):
        raise ValueError("expected noise none or present and a jump count from 0 to 3 or some")
    claims = dict(real) | {name: bool(given[name]) for name in data.CLAIMS if name in given}
    claims |= {"noise": int(given.get("noise") == "present"), "jumps": data.SOME if jumps == "some" else jumps if jumps is not None else -1,
               "family": data.OTHER if family == "other" else data.FACT_FAMILIES.index(family) if family else -1}
    on = {name: name in given and (given[name] is not False or name in data.CLAIMS) for name in data.FACTS}
    true = lambda name: (name in data.FACT_VALUES or claims[name] == real[name]
                         or name == "jumps" and claims[name] == data.SOME and real["jumps"] >= 1)
    shown = [{"key": name, "true": bool(true(name))} for name in data.FACTS if on[name]]
    tensors = {name: torch.tensor([float(value)]) for name, value in claims.items()}
    tensors |= {name: tensors[name].long() for name in data.FACT_CHOICES} | {name: tensors[name].bool() for name in data.CLAIMS}
    return data.fact_inputs(tensors, torch.tensor([[on[name] for name in data.FACTS]])), shown


def observe(spec: dict) -> tuple[dict, dict]:
    """Observe one field by the training code; return the network inputs and the truth of the observation."""
    cells = np.clip(np.asarray(spec["cells"], dtype=float), 2.05, 16.0)
    h, latest = float(spec["h"]), float(spec["t"])
    if cells.shape != (data.CELLS,) or not 1e-4 <= h <= 1e4 or not latest > 0:
        raise ValueError(f"expected {data.CELLS} exponents, 1e-4 <= h <= 1e4 and t > 0")
    s, seed = scenario(spec), int(spec.get("seed", 0))
    gen = torch.Generator().manual_seed(seed)
    solved = data.solve_fields(cells[None], np.array([h]), threads=1)
    hit = data.solved_hit(solved, 0)
    if not math.isfinite(hit):
        raise ValueError("the simulation did not resolve arrival")
    times = data.series_times(np.random.default_rng(seed), s, np.array([latest]), hit)[0]
    one = bank(cells, h, times, solved)
    hh = torch.tensor([h], dtype=torch.float64)
    given = spec.get("x")
    if given is not None:
        validate(given, given)
        x = torch.tensor([given], dtype=torch.float64)
        noisy = data.corrupt(data.decode(one.u[:, -1]).double() * h, x, hh, s, gen)
        batch = data.inputs(x, noisy["u"], torch.ones_like(x, dtype=torch.bool))
        truth = {"kind": noisy["kind"], "present": noisy["present"], "sigma": noisy["sigma"], "level": noisy["level"]}
        floor = 10 ** NOISE_FLOOR
        truth["targets"] = {"tier": torch.full((1, x.shape[1]), -1.0), "multiplier": torch.full((1, x.shape[1]), math.nan),
                            "fault": torch.zeros(1, x.shape[1]), "sigma": torch.log10(noisy["sigma"].clamp_min(floor))}
        multi, profiles = False, data.decode(one.u[0, -1:]).double() * h
    else:
        batch = data.observe(one, s, 1, gen, rows=torch.zeros(1, dtype=torch.long))
        targets = batch["targets"]
        truth = {"kind": targets["kind"].long(), "present": targets["present"], "sigma": 10 ** targets["sigma"].double(),
                 "level": batch["level"].double(), "faults": batch["faults"][0], "labels": targets["fault"][0],
                 "visible": batch["visible"][0], "tier": targets["tier"][0], "tiers": batch.get("labels"),
                 "targets": targets}
        multi, profiles = int(batch["readings"][0]) > 1, batch["profiles"][0].double()
    errors = shared_errors(spec, multi, gen)
    reported = batch["v"].double() * batch["scale"].double()[:, None]
    time_ = batch["time"].double()
    if bool(errors["on"].any()):
        reported = data.apply_shared(reported, errors, hh, 1 - time_[..., 2])
        time_ = data.clocked(time_, errors)
    batch = data.inputs(batch["x"].double(), reported, batch["mask"], time_)
    truth |= {"reported": reported, "profiles": profiles, "errors": errors, "times": times}
    batch["facts"], truth["facts"] = stated_facts(spec, actual(spec, batch, truth))
    return batch, truth


def view(batch: dict, truth: dict, h: float) -> dict:
    """Return the observed samples per reading and sensor with the true noise, faults and shared errors."""
    mask = batch["mask"][0]
    time_ = batch["time"][0][mask]
    reading, sensor = time_[:, 0].long(), time_[:, 3].long()
    floor = 10 ** NOISE_FLOOR
    level = float(truth["level"][0])
    out = {"x": batch["x"][0][mask].double().round(decimals=6).tolist(), "u": truth["reported"][0][mask].tolist(), "reading": reading.tolist(),
           "sensor": sensor.tolist(), "level": level, "noise": math.log10(max(level / h, floor)), "kind": int(truth["kind"][0]),
           "sigma": torch.log10(truth["sigma"][0].clamp_min(floor)).round(decimals=4).tolist(),
           "present": truth["present"][0].int().tolist(),
           "profiles": [p.round(decimals=6).tolist() for p in truth["profiles"][: int(reading.max()) + 1]],
           "shared": {name: float(truth["errors"]["value"][0, k]) for k, name in enumerate(SHARED) if truth["errors"]["on"][0, k]},
           "facts": truth["facts"]}
    if "faults" in truth:
        count = int(sensor.max()) + 1
        given = truth["tiers"][0].tolist() if truth.get("tiers") is not None else [0] * count
        out["sensors"] = [{"family": FAULT_FAMILIES[int(f)], "label": int(lab), "visible": bool(v), "tier": int(k),
                           "tier_label": int(g)}
                          for f, lab, v, k, g in zip(truth["faults"][:count].tolist(), truth["labels"][:count].tolist(),
                                                     truth["visible"][:count].tolist(), truth["tier"][:count].tolist(),
                                                     given[:count])]
    return out


def estimate(model: "Model", batch: dict, seed: int = 0) -> dict:
    """Return the network's quantiles, p(x) bands, jump probabilities, sample curves and forward time."""
    net, step = model.get()
    batch = {key: value.to(model.device) for key, value in batch.items()}
    start = time.perf_counter()
    result = describe(net, batch, [0], model.curve, draws=DRAWS, seed=seed, ranges=model.ranges)[0]
    return result | {"step": step, "seconds": time.perf_counter() - start, "level": None if model.curve is None else 2 * model.curve}


def endpoint(fn):
    async def handle(request: Request) -> JSONResponse:
        body = await request.body()
        if len(body) > LIMIT:
            return JSONResponse({"error": "request too large"}, 413)
        try:
            return JSONResponse(await run_in_threadpool(fn, json.loads(body)))
        except ERRORS as error:
            return JSONResponse({"error": str(error)}, 400)
    return handle


class Playground:
    """Playground routes over the checkpoints of every run; networks load on first use."""

    MODELS = 3
    SAVED = 200
    SCORED = 12

    def __init__(self, runs: Path, device: str = "cpu"):
        self.runs, self.device = Path(runs), device
        self.models, self.lock = {}, threading.Lock()
        self.searching, self.progress = threading.Lock(), {"running": False}
        self.building, self.scoring, self.ladder, self.scored = threading.Lock(), threading.Lock(), (None, {}), {}

    def path(self, body: dict) -> Path:
        """Return the state file of the run's latest checkpoint or of one of its backups."""
        run, backup = str(body.get("run") or ""), body.get("checkpoint")
        names = [run] + ([str(backup)] if backup else [])
        if not run or any(Path(name).name != name or name.startswith(".") for name in names):
            raise ValueError("unknown run or checkpoint")
        path = self.runs / run / ("backups/" + str(backup) if backup else "") / "state.pt"
        if not path.exists():
            raise FileNotFoundError(f"{run} has no checkpoint {backup or 'state.pt'}")
        return path

    def model(self, body: dict) -> Model:
        path = self.path(body)
        with self.lock:
            model = self.models.pop(path, None) or Model(path, self.device)
            self.models[path] = model
            while len(self.models) > self.MODELS:
                self.models.pop(next(iter(self.models)))
            return model

    def predict(self, body: dict) -> dict:
        """Estimate from raw samples, or observe a spec and estimate it with the first and an optional second network."""
        if "observe" not in body:
            validate(body["x"], body["u"])
            x = torch.tensor([body["x"]], dtype=torch.float64)
            return estimate(self.model(body), data.inputs(x, torch.tensor([body["u"]], dtype=torch.float64),
                                                          torch.ones_like(x, dtype=torch.bool)))
        spec = body["observe"]
        batch, truth = observe(spec)
        seed = int(spec.get("seed", 0))
        out = estimate(self.model(body), batch, seed) | {"observed": view(batch, truth, float(spec["h"]))}
        if body.get("second"):
            try:
                bare = batch | {"facts": torch.zeros_like(batch["facts"])} if body["second"].get("bare") else batch
                out["second"] = estimate(self.model(body["second"]), bare, seed)
            except ERRORS as error:
                out["second"] = {"error": str(error)}
        return out

    def suggest(self, body: dict) -> dict:
        """Search sensor purchases for an observed spec; progress is published on the design topic."""
        settings = Settings.parse(body.get("design"))
        batch, _ = observe(body["observe"])
        model = self.model(body)
        net, step = model.get()
        if not self.searching.acquire(blocking=False):
            raise ValueError("another sensor search is running")
        try:
            self.progress = {"id": body.get("id"), "running": True, "done": 0, "total": 1, "note": "Drawing truths."}
            update = lambda done, total, note: self.progress.update(done=done, total=total, note=note)
            return search(net, batch, settings, update) | {"step": step}
        finally:
            self.progress = self.progress | {"running": False}
            self.searching.release()

    def place(self, body: dict) -> dict:
        """Place purchases under the true field; return horizon estimates without and with them."""
        settings = Settings.parse(body.get("design"))
        spec = body["observe"]
        batch, truth = observe(spec)
        items = [Item.parse(value, settings) for value in body.get("purchases") or []]
        interval = float(body["interval"])
        if not interval > 0:
            raise ValueError("expected a positive interval")
        model = self.model(body)
        net, step = model.get()
        cells = np.clip(np.asarray(spec["cells"], dtype=float), 2.05, 16.0)
        hidden = truth_of({"targets": truth["targets"]}, cells, float(spec["h"]), float(spec["t"]))
        design = Design(batch, settings)
        world = truth_world(batch, design, settings, hidden, interval, 1, int(spec.get("seed", 0)) + 11)
        elapsed = world.t + settings.horizon * world.interval
        out = {"step": step, "t": float(elapsed[0]), "front": float(world.front[0, -1]), "interval": interval,
               "cells": world.field[0].tolist()}
        for name, chosen in (("without", []), ("with", items)):
            inputs, info = design.inputs(world, chosen, True, detail=True)
            out[name] = outcome(net, inputs, world, elapsed, settings.target)
            out[name]["estimate"] = estimate(model, inputs, int(spec.get("seed", 0)))
            if chosen:
                new = info["new"] & (info["age"] == 0)
                out["bought"] = [{"x": float(x), "u": float(u), "tier": int(k)} for x, u, k in
                                 zip(info["x"][new], info["u"][0, new], info["label"][new] - 1)]
        out["change"] = {k: out["with"][k] - out["without"][k] for k in out["without"] if k != "estimate" and k in out["with"]}
        return out

    def rungs(self) -> dict:
        """Return the ladder snapshots with cached posteriors, rebuilt when a posterior cache changes."""
        from . import exact
        files = sorted(self.runs.glob(f".reference/exact-{exact.VERSION}-*/*.json"))
        stamp = tuple((f.name, f.stat().st_mtime) for f in files)
        with self.building:
            if stamp != self.ladder[0]:
                self.ladder = stamp, exact.gallery(self.runs) if files else {}
            return self.ladder[1]

    def view(self, body: dict, key: str, rung: dict) -> dict:
        """Return the network's view of a rung; a run's latest checkpoint keeps it in its reference file."""
        from . import exact
        model, latest, ladder = self.model(body), not body.get("checkpoint"), self.ladder[0]
        store, listed = model.path.parent / REFERENCE, [list(entry) for entry in ladder]

        def cached(stamp: float) -> dict | None:
            with self.lock:
                return self.scored.get((model.path, stamp, key, ladder))

        if (found := cached(model.path.stat().st_mtime)) is not None:
            return found
        with self.scoring:
            stamp = model.path.stat().st_mtime
            if (found := cached(stamp)) is not None:
                return found
            saved = read_json(store) if latest else None
            fresh = bool(saved) and saved.get("stamp") == stamp and saved.get("ladder") == listed
            found = saved["rungs"].get(key) if fresh else None
            if found is None:
                net, step = model.get()
                stamp = model.stamp
                found = exact.network_view(net, rung, model.curve) | {"step": step}
                if latest:
                    rungs = saved["rungs"] if fresh and saved["stamp"] == stamp else {}
                    write_json(store, {"stamp": stamp, "ladder": listed, "rungs": rungs | {key: found}})
            with self.lock:
                self.scored[model.path, stamp, key, ladder] = found
                while len(self.scored) > self.SCORED:
                    self.scored.pop(next(iter(self.scored)))
        return found

    def reference(self, body: dict) -> dict:
        """Return a rung's per-snapshot gaps between posterior and network, and one snapshot from both."""
        rungs = self.rungs()
        listing = [{"key": key, "title": rung["title"], "note": rung["note"], "count": len(rung["frames"])}
                   for key, rung in rungs.items()]
        if not rungs:
            return {"rungs": listing}
        key = body.get("rung") or listing[0]["key"]
        if key not in rungs:
            raise ValueError("unknown ladder rung")
        rung = rungs[key]
        index = int(body.get("index") or 0)
        if not 0 <= index < len(rung["frames"]):
            raise ValueError("unknown snapshot")
        view = self.view(body, key, rung)
        return {"rungs": listing, "rung": key, "step": view["step"], "gaps": view["gaps"], "index": index,
                "frame": rung["frames"][index], "posterior": rung["posteriors"][index],
                "network": view["predictions"][index]}

    def status(self) -> dict:
        return self.progress

    def topics(self) -> dict:
        return {"design": lambda message: Call(message["id"], self.status, 0.25)}

    def saved(self, body: dict | None = None, path: Path | None = None) -> dict:
        """Return the saved cases, after storing a named case or deleting it when its value is null."""
        path = path or self.runs / ".playground" / "saved.json"
        with self.lock:
            items = read_json(path, [])
            if body is None:
                return {"saved": items}
            name = str(body.get("name") or "").strip()
            if not 1 <= len(name) <= 60:
                raise ValueError("a name of 1 to 60 characters is required")
            items = [item for item in items if item["name"] != name]
            value = body.get("value")
            if value is not None:
                if not isinstance(value, dict) or len(items) >= self.SAVED:
                    raise ValueError(f"expected a case object and at most {self.SAVED} saved cases")
                items.append({"name": name, "value": value})
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, items)
            return {"saved": items}

    def routes(self) -> list[Route]:
        return [Route("/api/play/saved", lambda request: JSONResponse(self.saved()), methods=["GET"]),
                Route("/api/play/saved", endpoint(self.saved), methods=["POST"]),
                Route("/api/play/solve", endpoint(lambda b: simulate(b["cells"], float(b["h"]))), methods=["POST"]),
                Route("/api/play/predict", endpoint(self.predict), methods=["POST"]),
                Route("/api/play/suggest", endpoint(self.suggest), methods=["POST"]),
                Route("/api/play/place", endpoint(self.place), methods=["POST"]),
                Route("/api/play/reference", endpoint(self.reference), methods=["POST"])]

    def meta(self) -> dict:
        return {"play": choices()}
