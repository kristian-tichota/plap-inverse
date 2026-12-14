import argparse
import copy
import hashlib
import math
import os
import platform
import random
import re
import shutil
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import torch
from kit import Run, atomic, read_json, write_json
from kit import params as P

from . import data, evaluate
from .data import (CALIBRATION, CALIBRATION_MIX, CLASSES, FAMILIES, FAULT_FAMILIES, FAULT_TITLES, LABELS, LAW_TITLES,
                   LAWS, OTHERS, PAIRED, REFERENCE_MODES, SHARED, SHARED_TITLES, TESTS, TITLES, TRAIN, Bank, bank_fields,
                   make_bank, observe, split, take_rows)
from .model import (CLASS_ROWS, EXTRA, INPUTS, Network, growth, grown, includes, law_classes, packing, placed,
                    slot_values)
from .params import Params, saved
from .playground import flex_cases

LEGACY = ("status", "note", "step", "steps", "eta")
MARKED = ("lr", "batch", "warmdown", "ema_share", "single", "faulty", "mixed", "common", "tiers", "physics", "facts")
RESETS = ("single", "faulty", "mixed", "common", "tiers", "physics", "facts")
EMA_RAMP = 0.1
AHEAD = 4
SETS = ".sets"
COMPILE_BEAT = 5.0
SAMPLE_EVERY = 60.0
NAMES = {"classes": [TITLES[name] for name in CLASSES], "families": {name: TITLES[name] for name in FAMILIES},
         "faults": [FAULT_TITLES[name] for name in FAULT_FAMILIES], "shared": [SHARED_TITLES[name] for name in SHARED],
         "labels": list(LABELS), "laws": [LAW_TITLES[name] for name in LAWS]}
OUTPUTS = {"joint": ("the joint distribution",), "noise": ("σ(x)", "the noise type"), "faults": ("sensor faults",),
           "errors": ("noise presence", "shared errors"), "tiers": ("sensor quality",), "physics": ("other laws",)}
Report = Callable[[int, int, str, str], None]


class Stopped(Exception):
    """Raised when a stop is requested before training starts."""


class Phases:
    """Time the data, model and update phases of steps, with CUDA events on a GPU, read when a row is written."""

    NAMES = ("data", "model", "update")

    def __init__(self, cuda: bool):
        self.cuda, self.steps = cuda, []

    def mark(self):
        if not self.cuda:
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def read(self) -> dict:
        """Return mean milliseconds per step of each phase since the last read."""
        if not self.steps:
            return {}
        if self.cuda:
            torch.cuda.synchronize()
        gap = (lambda a, b: a.elapsed_time(b)) if self.cuda else (lambda a, b: 1e3 * (b - a))
        out = {name: sum(gap(m[i], m[i + 1]) for m in self.steps) / len(self.steps) for i, name in enumerate(self.NAMES)}
        self.steps = []
        return out


def parse(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the network on snapshots of p(x)-Laplacian solutions.")
    parser.add_argument("name")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--resume", action="store_true", help="continue from state.pt")
    P.add_arguments(parser, Params)
    return parser.parse_args(argv)


def faulted(head: str | None) -> bool:
    """Return whether outputs head train on sensor faults."""
    return includes(head or "legacy", "faults")


def tiered(head: str | None) -> bool:
    """Return whether outputs head train on sensor tiers."""
    return includes(head or "legacy", "tiers")


def physical(head: str | None) -> bool:
    """Return whether outputs head train on other laws."""
    return includes(head or "legacy", "physics")


def gained(old: str, new: str) -> list[str]:
    """Return the outputs that new adds to old."""
    return [text for level, texts in OUTPUTS.items() if includes(new, level) and not includes(old, level) for text in texts]


def tracked(config: dict) -> dict:
    """Return the marked parameters of a config that act on its training."""
    return {k: config[k] for k in MARKED if k in config and (k != "faulty" or faulted(config.get("head")))
            and (k != "tiers" or tiered(config.get("head"))) and (k != "physics" or physical(config.get("head")))}


def padded_moments(net: Network, saved: dict, before: list[str] | None = None) -> dict:
    """Return optimizer state by parameter name, with zero moments for new input columns, law classes and parameters."""
    names = [name for name, _ in net.named_parameters()]
    order = names if before is None else before
    saved["state"] = {names.index(name): saved["state"][i] for i, name in enumerate(order)
                      if i in saved["state"] and name in names}
    for name in INPUTS:
        columns = net.get_parameter(name).shape[1]
        moments = saved["state"].get(names.index(name), {})
        for key in ("exp_avg", "exp_avg_sq"):
            if key in moments:
                moments[key] = torch.nn.functional.pad(moments[key], (0, columns - moments[key].shape[1]))
    for name in CLASS_ROWS:
        if name not in names:
            continue
        rows = net.get_parameter(name).shape[0]
        moments = saved["state"].get(names.index(name), {})
        for key in ("exp_avg", "exp_avg_sq"):
            if key in moments and moments[key].shape[0] < rows:
                extra = moments[key].new_zeros((rows - moments[key].shape[0], *moments[key].shape[1:]))
                moments[key] = torch.cat([moments[key], extra])
    saved["param_groups"][0]["params"] = list(range(len(names)))
    return saved


def grown_moments(net: Network, saved: dict, before: list[str]) -> dict:
    """Return optimizer state of a grown network; added entries take their tensor's mean second moment."""
    old = {name: saved["state"][i] for i, name in enumerate(before) if i in saved["state"]}
    layer = lambda name: re.match(r"(.*\.layers\.)(\d+)(\..*)", name)
    last = {}
    for found in filter(None, map(layer, old)):
        last[found[1]] = max(last.get(found[1], 0), int(found[2]))
    state = {}
    for i, (name, p) in enumerate(net.named_parameters()):
        found = layer(name)
        source = name if name in old or not found or found[1] not in last else f"{found[1]}{last[found[1]]}{found[3]}"
        if source not in old:
            continue
        moments = old[source]
        square = moments["exp_avg_sq"].to(p.device)
        state[i] = {"step": moments["step"].clone(),
                    "exp_avg": placed(name, moments["exp_avg"].to(p.device), torch.zeros_like(p))[0] if source == name
                    else torch.zeros_like(p),
                    "exp_avg_sq": placed(name, square, torch.full_like(p, float(square.mean())))[0]}
    saved["state"] = state
    saved["param_groups"][0]["params"] = list(range(len(list(net.parameters()))))
    return saved


def compile_counts() -> dict:
    """Return Triton kernels sent to the compiler and graphs found in or missing from the cache."""
    from torch._dynamo.utils import counters

    c = counters["inductor"]
    return {"kernels": c["async_compile_cache_miss"], "cached": c["fxgraph_cache_hit"], "fresh": c["fxgraph_cache_miss"]}


def compile_key(args) -> str:
    """Return the key of a compile record: network shapes, batch, groups, machine and torch version."""
    shape = (args.width, args.depth, args.heads, args.decoder, args.head, args.batch, args.groups, platform.node(),
             torch.__version__)
    return hashlib.sha1(repr(shape).encode()).hexdigest()[:12]


def clock_text(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"


def compile_text(now: dict, elapsed: float, previous: dict | None) -> str:
    """Return the progress line of a compile from its counts and the record of the last one."""
    if now["kernels"] == 0 and now["cached"]:
        return f"Loading compiled graphs from the cache: {now['cached']} found · {clock_text(elapsed)}."
    if not previous or not previous.get("kernels"):
        return (f"Compiling: {now['kernels']:,} kernels and {now['fresh']} graphs in {clock_text(elapsed)}; the first "
                "compile of this network on this machine has no estimate.")
    total, rate = previous["kernels"], now["kernels"] / max(elapsed, 1e-9)
    left = (total - now["kernels"]) / rate if rate > 0 else previous["seconds"] - elapsed
    eta = f"about {clock_text(max(left, 0.0))} left" if now["kernels"] < total else "finishing"
    return (f"Compiling: {now['kernels']:,} of about {total:,} kernels · {clock_text(elapsed)} so far · {eta} "
            f"(last compile {clock_text(previous['seconds'])}).")


def decay_start(args) -> int:
    """Return the first step of the linear learning-rate decay to zero at the target."""
    return args.steps - math.ceil(args.warmdown * args.steps)


def schedule(step: int, args, warm_from: int = 0) -> float:
    """Return the learning-rate factor: warm-up after the start or a growth, constant, then decay to zero."""
    warm = min(1.0, (step - warm_from + 1) / args.warmup)
    start = decay_start(args)
    if step < start:
        return warm
    done = min(1.0, (step - start) / max(1, args.steps - start))
    return warm * (1.0 - done if args.warmdown_shape == "linear" else 1.0 - math.sqrt(done))


def rewarms(state: dict, args) -> bool:
    """Return whether a state that decayed toward an earlier target must warm up again."""
    began = state.get("decay_from")
    return began is not None and state["step"] > began and decay_start(args) > began


def bank_key(scenario, count: int, times: int, seed: int) -> str:
    """Return the cache key of a bank; observation settings do not enter it."""
    constants = (data.CELLS, data.GRID, data.QUERIES, data.JUMP, data.GAP, data.FORMAT)
    return hashlib.sha1(repr((bank_fields(scenario), count, times, seed, constants)).encode()).hexdigest()[:12]


def observation_key(*scenarios) -> str:
    """Return a cache key that changes with any setting of the given scenarios."""
    return hashlib.sha1(repr((scenarios, data.FORMAT)).encode()).hexdigest()[:8]


def group(key: str, s: data.Scenario) -> str:
    """Return trained, or the held-out property: fields, noise, layout, readings, shared errors, faults or tiers."""
    if s.split != data.HELD:
        return "trained"
    if s.laws:
        return "physics"
    if s.tiers > 0:
        return "tiers"
    if s.faults:
        return "faults"
    if s.common > 0:
        return "shared"
    if s.readings[1] > 1:
        return "readings"
    if key not in PAIRED:
        return "fields"
    noise = lambda c: (c.noises, c.sigma, c.rate, c.clean, c.mixed, c.layers, c.extras)
    return "noise" if noise(s) != noise(TESTS["standard"]) else "layout"


def describe_sets() -> dict:
    """Return title, note, split, group and whether a set has only untrained noise families."""
    return {key: {"title": s.title, "note": s.note, "split": s.split, "group": group(key, s),
                  "unknown": all(data.label(name) == data.UNKNOWN for name, _ in s.noises)} for key, s in TESTS.items()}


def cached_bank(runs: Path, scenario, count: int, times: int, seed: int, threads: int, report: Report, label: str) -> Bank:
    """Load a bank from runs/.bank or solve and store it."""
    path = Path(runs) / ".bank" / f"{bank_key(scenario, count, times, seed)}.pt"
    if path.exists():
        return Bank(**torch.load(path))
    progress = lambda done: report(done, count, "field", f"Solving {label}: {done:,} of {count:,} fields.")
    bank = make_bank(scenario, count, times, seed, threads=threads, progress=progress)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic(path) as tmp:
        torch.save(vars(bank), tmp)
    return bank


def fixed_set(runs: Path, scenario, count: int, seed: int, threads: int, device, report: Report,
              modes: tuple | None = None) -> dict:
    """Return one snapshot of each field of a cached bank, with samples drawn from a fixed seed."""
    bank = cached_bank(runs, scenario, count, scenario.stored, 10_000 + seed, threads, report,
                       f"test set {scenario.title}").to(device)
    rows = torch.arange(bank.h.shape[0], device=device)
    return observe(bank, scenario, rows.shape[0], torch.Generator(device).manual_seed(20_000 + seed), rows,
                   facts=1.0 if modes else None, modes=modes)


def set_seed(key: str) -> int:
    """Return the seed index of a test set; a paired set takes its partner's."""
    return list(TESTS).index(PAIRED.get(key, key))


class Held(Mapping):
    """Batches kept as files in a folder; reading one loads it onto the device."""

    def __init__(self, folder: Path, device):
        self.folder, self.device, self.names = folder, device, []
        folder.mkdir(parents=True, exist_ok=True)

    def put(self, key: str, batch: dict) -> None:
        torch.save(batch, self.folder / f"{key}.pt")
        self.names.append(key)

    def __getitem__(self, key: str) -> dict:
        if key not in self.names:
            raise KeyError(key)
        return torch.load(self.folder / f"{key}.pt", map_location=self.device)

    def __contains__(self, key) -> bool:
        return key in self.names

    def __iter__(self):
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.names)


def test_sets(runs: Path, count: int, threads: int, device, report: Report, folder: Path) -> Held:
    """Return the fixed test sets kept as files; a paired set shares the seeds of its partner."""
    sets = Held(folder, device)
    for key, scenario in TESTS.items():
        sets.put(key, fixed_set(runs, scenario, count, set_seed(key), threads, device, report))
    return sets


def calibration_set(runs: Path, count: int, threads: int, device, report: Report) -> dict:
    return fixed_set(runs, CALIBRATION, count, 30_000, threads, device, report)


def calibration_mix(runs: Path, count: int, threads: int, device, report: Report, faulty: float = 0.0,
                    tiers: float = 0.0, modes: tuple | None = None) -> dict:
    """Return the fixed training-distribution set, or its fields with every snapshot told facts in the given modes."""
    return fixed_set(runs, replace(CALIBRATION_MIX, faulty=faulty, tiers=tiers), count, 30_001, threads, device, report,
                     modes)


def listing(items: list[str]) -> str:
    """Join words as a list: a, b and c."""
    return " and ".join([", ".join(items[:-1]), items[-1]] if len(items) > 1 else items)


def baseline(runs: Path, bank: Bank, sets: dict, args: Params, report: Report) -> dict:
    """Return the table fit on every set, cached per set and observation settings."""
    key = bank_key(TRAIN, args.bank, args.times, args.seed)
    cache = Path(runs) / ".baseline" / f"{key}-{args.test}-{args.fit_count}-{evaluate.METRICS}.json"
    stored, result = read_json(cache) or {}, {}
    for i, name in enumerate(sets):
        if TESTS[name].laws:
            continue
        tag = f"{name}-{set_seed(name)}-{observation_key(TESTS[name])}"
        if tag not in stored:
            report(i, len(sets), "set", f"Classical table fit, test set {i + 1} of {len(sets)}.")
            batch = sets[name]
            point, targets, ms = evaluate.table_fit(bank.to(batch["x"].device), batch, args.fit_count)
            stored[tag] = evaluate.errors(point, targets) | {"ms": ms}
            cache.parent.mkdir(parents=True, exist_ok=True)
            write_json(cache, stored)
        result[name] = stored[tag]
    return result


def fit(run: Run, args: Params, resume: bool) -> None:
    root, runs = run.dir, run.dir.parent

    def report(done: int, total: int, unit: str, message: str) -> None:
        run.progress(done, total, unit, message)
        if run.poll().stop:
            raise Stopped

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory * 2 ** 30 / total))
    torch.manual_seed(args.seed)
    run.progress(0, args.bank, "field", "Solving the training bank and the test sets.", phase="data", device=device)
    bank = cached_bank(runs, TRAIN, args.bank, args.times, args.seed, args.threads, report, "the training bank")
    keep = ("u",) if args.host_bank else ()
    bank = bank.to(device, keep=keep)
    sets = test_sets(runs, args.test, args.threads, device, report, root / SETS)
    faulty = lambda: args.faulty if faulted(args.head) else 0.0
    tiers = lambda: args.tiers if tiered(args.head) else 0.0
    physics = lambda: args.physics if physical(args.head) else 0.0
    others = (cached_bank(runs, OTHERS, args.others, args.times, args.seed, args.threads, report,
                          "the other laws").to(device, keep=keep) if physical(args.head) else None)
    calibrations = {}

    def calibration(modes: tuple | None = None) -> dict:
        """Return the calibration mix, or its fields told facts in the given modes, once per fault and tier shares."""
        rates = (faulty(), tiers())
        if rates not in calibrations:
            calibrations.clear()
            calibrations[rates] = {}
        built = calibrations[rates]
        if modes not in built:
            built[modes] = calibration_mix(runs, args.test, args.threads, device, report, *rates, modes)
        return built[modes]

    calibration()
    tests = describe_sets()
    write_json(root / "tests.json", tests)
    run.live(phase="baseline")
    write_json(root / "baseline.json", baseline(runs, bank, sets, args, report))
    torch.cuda.empty_cache()
    frames = evaluate.example_frames(sets, {key: s.title for key, s in TESTS.items()})
    moved = lambda cases: {group: [(name, {k: v.to(device) for k, v in batch.items()},
                                    {k: v.to(device) for k, v in targets.items()}) for name, batch, targets in items]
                           for group, items in cases.items()}
    flexes, told = moved(flex_cases()), moved(flex_cases(("h", "t")))

    net = Network(args.width, args.depth, args.heads, decoder=args.decoder, head=args.head).to(device)
    count = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01,
                            fused=device == "cuda")

    def objective(x, v, mask, scale, time, targets, pack, facts):
        slots = slot_values(targets["theta"], targets["h"], targets["t"]) if net.joint is not None else None
        with torch.autocast(device, dtype=torch.bfloat16):
            out = net(x, v, mask, scale, slots, time, pack, facts)
        return net.losses(out, targets)

    raw = list(net.parameters())
    average = {"net": None, "params": [], "from": 0}

    clock = {"serve": "ema"}

    def served() -> Network:
        """Return the network that evaluations and checkpoint users take."""
        return average["net"] if clock["serve"] == "ema" and average["net"] is not None else net

    def averaging(weights: dict | None = None, since: int | None = None) -> None:
        """Start, load or drop the averaged copy of the network according to ema_share."""
        if not args.ema_share:
            average.update(net=None, params=[])
            return
        if average["net"] is None:
            average["net"] = copy.deepcopy(net).eval().requires_grad_(False)
            average["params"] = list(average["net"].parameters())
            average["from"] = step if since is None else since
        if weights is not None:
            average["net"].load_state_dict(weights)
            average["net"].bound()

    torch._dynamo.config.recompile_limit = max(8, args.groups)
    forward = torch.compile(objective, dynamic=False) if args.compile else objective
    step, warm_from, decay_from = 0, 0, None
    state_path = root / "state.pt"
    branch = read_json(root / "branch.json")

    def mark(text: str, reset: bool = False) -> None:
        run.log(kind="mark", step=step, mark=text, **({"reset": True} if reset else {}))

    def restore(state: dict, fresh: bool = False) -> None:
        nonlocal step, warm_from, decay_from
        saved = state["config"]
        restart = fresh and bool(branch.get("restart"))
        step, decay_from = (0, None) if restart else (state["step"], state.get("decay_from"))
        run.truncate(step, kinds=("mark",))
        before, after = tracked(saved), tracked(P.values(args))
        if changes := [k for k in after if k in before and before[k] != after[k]]:
            mark(", ".join(f"{k} {before[k]:g} → {after[k]:g}" for k in changes),
                 reset=bool(set(changes) & set(RESETS)))
        plain = not any(name.endswith("q_norm.weight") for name in state["model"])
        head = saved.get("head", "legacy")
        size = (saved["width"], saved["depth"], saved["heads"], saved.get("decoder", 2))
        same = not plain and (*size, head) == (args.width, args.depth, args.heads, args.decoder, args.head)
        added = head != args.head
        if not same and (reason := growth(saved, P.values(args))):
            raise SystemExit(f"cannot continue this checkpoint: {reason}")
        fewer = physical(args.head) and (law_classes(state["model"]) or len(data.PHYSICS)) < len(data.PHYSICS)
        new = [*(["series readings"] if "single" not in saved and args.single < 1 else []),
               *(["blatant violations as a law class"] if fewer else []),
               *(["mixed noise"] if "mixed" not in saved and args.mixed > 0 else []),
               *(["shared errors"] if "common" not in saved and args.common > 0 else []),
               *(["stated facts"] if "facts" not in saved and args.facts > 0 else []),
               *(["yes-and-no facts"] if "facts" in saved and args.facts > 0 and
                 state["model"]["context.0.weight"].shape[1] < net.context[0].weight.shape[1] else [])]
        widened = f"training batches include {listing(new)} from here" if new else ""
        clock["serve"] = "raw" if state.get("serve") == "model" else "ema"
        weights = (lambda key: net.padded(state[key])) if same else (
            lambda key: grown(state, args.width, args.depth, args.head, key, heads=args.heads, decoder=args.decoder))
        start = "ema" if (fresh or added) and state.get("ema") and state.get("serve") != "model" else "model"
        net.load_state_dict(weights(start))
        net.bound()
        if "fact_embed.0.weight" not in state["model"] and "facts" in saved:
            mark("facts also reach the outputs directly, with values as sine and cosine octaves", reset=True)
        elif "fact_query.weight" not in state["model"] and "facts" in saved:
            mark("facts also reach every p(x) query directly", reset=True)
        average.update(net=None, params=[])
        if fresh:
            averaging(net.state_dict(), step)
            origin = f" at step {state['step']:,}, counting from 0" if restart else ""
            mark(f"branched from {branch.get('source', '?')}{origin}: {'averaged' if start == 'ema' else 'raw'} weights"
                 f"{'; ' + widened if widened else ''}", reset=True)
            run.event("branch", source=branch.get("source"), step=step)
        else:
            if widened:
                mark(widened, reset=True)
            if state.get("ema") and not plain and not added:
                averaging(weights("ema"), state.get("ema_from", 0))
            else:
                averaging(net.state_dict(), step)
        if same:
            opt.load_state_dict(padded_moments(net, state["opt"]))
            warm_from = step if fresh else state.get("warm_from", 0)
            return
        grew = size != (args.width, args.depth, args.heads, args.decoder)
        kept = not plain and includes(args.head, head) and (args.heads != saved["heads"] or args.width == saved["width"])
        if kept:
            with torch.device("meta"):
                before = [name for name, _ in Network(*size[:3], decoder=size[3], head=head).named_parameters()]
            opt.load_state_dict((grown_moments if grew else padded_moments)(net, state["opt"], before))
        else:
            opt.state.clear()
        warm_from = step
        more = gained(head, args.head)
        outputs = f"outputs {head} → {args.head}" + (f" with {listing(more)}" if more else "")
        mark("; ".join([*([f"grew to width {args.width}, {args.heads} heads, depth {args.depth} and decoder "
                           f"{args.decoder}"] if grew else []),
                        *(["query and key normalization added"] if plain else []),
                        *([outputs] if added else []),
                        *(["training data include sensor faults from here"] if faulted(args.head) and not faulted(head)
                          else []),
                        *(["training data include sensor tiers and late-joining sensors from here"]
                          if tiered(args.head) and not tiered(head) else []),
                        *(["training data include other laws from here"] if physical(args.head) and not physical(head)
                          else []),
                        "optimizer moments kept" if kept else "optimizer restarted"]), reset=added)
        run.event("grow", width=args.width, heads=args.heads, depth=args.depth, decoder=args.decoder, head=args.head,
                  normalized=plain, step=step)
        run.progress(step, args.steps, "step", f"Grew the network from width {size[0]}, {size[2]} heads, depth {size[1]} "
                     f"and decoder {size[3]}"
                     f"{', adding query and key normalization,' if plain else ''} at step {step:,}; the learning rate "
                     "warms up again.")

    def rewarm() -> None:
        nonlocal warm_from, decay_from
        if not rewarms({"step": step, "decay_from": decay_from}, args):
            return
        warm_from, decay_from = step, None
        run.event("rewarm", step=step)
        mark("the target grew after the learning-rate decay; the rate warms up again")
        run.progress(step, args.steps, "step", f"The target grew; the learning rate warms up again from step {step:,}.")

    loaded = resume and state_path.exists()
    if loaded:
        state = torch.load(state_path, map_location=device)
        restore(state, branch is not None and state.get("run") != root.name)
        rewarm()
        state = {key: state[key] for key in ("fresh", "calibration") if key in state}
    gen = torch.Generator(device).manual_seed(args.seed + step)
    feed = {"stream": None, "threads": 0, "starts": 0, "cursor": 0, "fresh": state.get("fresh", 0) if loaded and step else 0}

    def sync_stream():
        if args.stream == feed["threads"]:
            return
        if feed["stream"]:
            feed["stream"].close()
        feed["threads"], feed["starts"] = args.stream, feed["starts"] + 1
        seed = (args.seed, step, feed["starts"])
        feed["stream"] = args.stream and data.Stream(TRAIN, args.times, seed, args.stream, min(data.CHUNK, args.bank))
    clock |= {"mark": time.perf_counter(), "saved": step if loaded else None, "evaluated": step if loaded else None,
              "evaluation": None, "sample": -math.inf,
              "calibration": state.get("calibration") if loaded else None}
    clock["curve"] = (clock["calibration"] or {}).get("curve")

    def snapshot() -> dict:
        config = P.values(args) | {"params": count, "device": device, "tests": tests}
        ema = average["net"].state_dict() if average["net"] is not None else None
        return {"model": net.state_dict(), "ema": ema, "opt": opt.state_dict(), "step": step, "config": config, "run": root.name,
                "warm_from": warm_from, "decay_from": decay_from, "ema_from": average["from"], "fresh": feed["fresh"],
                "serve": "ema" if served() is not net else "model"}

    def checkpoint():
        if clock["evaluated"] == step:
            return
        save()
        start = time.perf_counter()
        took = f" (last one {clock_text(clock['evaluation'])})" if clock["evaluation"] else ""
        run.progress(step, args.steps, "step", f"Saved step {step:,}; evaluating{took}. A force stop now loses no "
                     "training.")
        net.eval()
        mix = calibration()
        losses = {"raw": evaluate.loss(net, mix)}
        if average["net"] is not None:
            losses["ema"] = evaluate.loss(average["net"], mix)
        clock["serve"] = "ema" if losses.get("ema", math.inf) <= losses["raw"] else "raw"
        model = served()
        out, pred = evaluate.predict(model, mix)
        curve, limit = evaluate.curve_width(out, mix["targets"]), evaluate.threshold(out)
        ranges = evaluate.range_limits(evaluate.range_scores(model, mix, out, pred))
        results = {key: evaluate.metrics(model, batch, curve, limit, ranges) for key, batch in sets.items()}
        seen = evaluate.metrics(model, observe(bank, TESTS["standard"], args.test,
                                               torch.Generator(device).manual_seed(30_000)), curve, limit, ranges)
        speed = evaluate.speed(model, sets["standard"])
        facts = evaluate.fact_report(model, mix, calibration(REFERENCE_MODES))
        gains = {g["key"]: g["nats"] for g in facts["groups"]} | {k: facts[k]["nats"] for k in ("all", "reference")}
        extra = {"averaged": int(model is not net), "raw": {"loss": evaluate.loss(net, sets["standard"])},
                 "attention": evaluate.attention_peaks(net, mix), "facts": gains}
        if average["net"] is not None:
            extra["ema"] = {"loss": evaluate.loss(average["net"], sets["standard"])}
        run.log(**P.flatten({"kind": "eval", "step": step, "sets": results, "seen": seen, "speed_us": speed,
                             "curve_level": 2 * curve, "flex": evaluate.flex_scores(model, flexes),
                             "flex_told": evaluate.flex_scores(model, told)} | extra))
        predictions = evaluate.example_predictions(model, sets, frames, curve, ranges)
        write_json(root / "examples.json", {"step": step, "frames": frames, "predictions": predictions} | NAMES)
        write_json(root / "calibration.json", {
            "step": step, "level": 2 * curve, "threshold": limit, "range": ranges, "strata": evaluate.strata(model, sets),
            "classes": evaluate.classes(model, sets["standard"], limit),
            "pit": {key: evaluate.histograms(model, sets[key]) for key in ("standard", "fine")}})
        report = evaluate.fault_report(model, sets)
        if report:
            write_json(root / "faults.json", {"step": step} | report)
        report = evaluate.error_report(model, sets)
        if report:
            write_json(root / "errors.json", {"step": step} | report)
        write_json(root / "facts.json", {"step": step} | facts)
        with atomic(state_path, backups=1) as tmp:
            torch.save(snapshot() | {"calibration": {"curve": curve, "threshold": limit, "range": ranges}}, tmp)
        clock["calibration"] = {"curve": curve, "threshold": limit, "range": ranges}
        run.saved(step=step)
        net.train()
        torch.cuda.empty_cache()
        clock["evaluated"], clock["curve"], clock["evaluation"] = step, curve, time.perf_counter() - start
        clock["mark"] += clock["evaluation"]

    def save() -> None:
        """Write the restorable state without evaluating, keeping the last calibration."""
        if clock["saved"] == step:
            return
        start = time.perf_counter()
        with atomic(state_path, backups=1) as tmp:
            torch.save(snapshot() | ({"calibration": clock["calibration"]} if clock["calibration"] else {}), tmp)
        run.saved(step=step)
        clock["saved"] = step
        clock["mark"] += time.perf_counter() - start

    def show(batch: dict) -> None:
        """Write one snapshot of the current training batch and the network's estimate to sample.json."""
        start = time.perf_counter()
        model = served()
        i = random.Random(step).randrange(batch["x"].shape[0])
        prediction = evaluate.describe(model, batch, [i], clock["curve"], draws=6, seed=step)[0]
        write_json(root / "sample.json", {
            "step": step, "t": time.time(), "every": SAMPLE_EVERY, "averaged": model is not net,
            "frame": {"set": "train", "kind": "any", "title": TRAIN.title} | evaluate.frame(batch, i),
            "prediction": prediction} | NAMES)
        clock["sample"] = time.perf_counter()
        clock["mark"] += clock["sample"] - start

    first = ("Compiling the network for each length group; the first steps take a few minutes."
             if args.compile else "Training.")
    run.progress(step, args.steps, "step", first, phase="training", params=count)
    if step == 0:
        checkpoint()
    record = runs / ".compile" / f"{compile_key(args)}.json"
    compiled = threading.Event()
    began, base = time.perf_counter(), compile_counts()
    since = lambda: {k: v - base[k] for k, v in compile_counts().items()}

    def heartbeat() -> None:
        previous = read_json(record)
        while not compiled.wait(COMPILE_BEAT):
            run.progress(step, args.steps, "step", compile_text(since(), time.perf_counter() - began, previous))

    if args.compile:
        threading.Thread(target=heartbeat, daemon=True).start()
    else:
        compiled.set()
    phases = Phases(device == "cuda")
    marked = tracked(P.values(args))
    sums, n, stock = {}, 0, []
    clock["mark"] = time.perf_counter()
    try:
        while step < args.steps:
            polled = run.poll()
            if polled.save:
                save()
            if run.stopping:
                break
            if changed := [k for k in marked if k in polled.params and polled.params[k] != marked[k]]:
                mark(", ".join(f"{k} {marked[k]:g} → {polled.params[k]:g}" for k in changed),
                     reset=bool(set(changed) & set(RESETS)))
                marked.update({k: polled.params[k] for k in changed})
            if {"steps", "warmdown"} & set(polled.params):
                rewarm()
            if decay_from is None and step >= decay_start(args):
                decay_from = step
                run.event("decay", step=step)
            sync_stream()
            if feed["stream"] and (rows := feed["stream"].poll()) is not None:
                feed["cursor"] = bank.replace(rows, feed["cursor"])
                feed["fresh"] += rows.h.shape[0]
            for group in opt.param_groups:
                group["lr"] = args.lr * schedule(step, args, warm_from)
            marks = [phases.mark()]
            if not stock:
                drawn = observe(bank, TRAIN, AHEAD * args.batch, gen, stratified=True, single=args.single,
                                faulty=faulty(), mixed=args.mixed, common=args.common, tiers=tiers(), others=others,
                                physics=physics(), facts=args.facts)
                stock = [take_rows(drawn, rows) for rows in torch.arange(AHEAD * args.batch, device=device)
                         .view(args.batch, AHEAD).t()]
            batch = stock.pop(0)
            marks.append(phases.mark())
            grads = []
            for chunk in split(batch, TRAIN, args.groups):
                pack = packing(chunk["mask"], chunk["capacity"]) if args.compile and device == "cuda" and net.flex else None
                parts = forward(chunk["x"], chunk["v"], chunk["mask"], chunk["scale"], chunk["time"], chunk["targets"],
                                pack, chunk["facts"])
                share = chunk["x"].shape[0] / batch["x"].shape[0]
                found = torch.autograd.grad(sum(parts.values()) * share, raw, materialize_grads=True)
                if grads:
                    torch._foreach_add_(grads, found)
                else:
                    grads = list(found)
                del found
                for key, value in parts.items():
                    sums[key] = sums.get(key, 0.0) + value.detach() * share
            for p, g in zip(raw, grads):
                p.grad = g
            marks.append(phases.mark())
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            net.bound()
            if (average["net"] is None) != (not args.ema_share):
                averaging()
            if average["net"] is not None:
                with torch.no_grad():
                    life = min(args.ema_share * args.steps, EMA_RAMP * (step + 1 - average["from"]))
                    torch._foreach_lerp_(average["params"], raw, 1 - 0.5 ** (1 / max(1.0, life)))
            opt.zero_grad(set_to_none=True)
            marks.append(phases.mark())
            phases.steps.append(marks)
            step += 1
            if not compiled.is_set():
                compiled.set()
                done = since()
                if done["kernels"]:
                    record.parent.mkdir(parents=True, exist_ok=True)
                    write_json(record, {"kernels": done["kernels"], "graphs": done["fresh"],
                                        "seconds": time.perf_counter() - began})
                run.progress(step, args.steps, "step", f"Compiled {done['kernels']:,} kernels in "
                             f"{clock_text(time.perf_counter() - began)}; training.")
            sums["grad"] = sums.get("grad", 0.0) + grad.detach()
            n += 1
            run.progress(step, args.steps, "step")
            if step % args.log_every == 0 or step == args.steps:
                values = {key: float(value) / n for key, value in sums.items()}
                grad_norm = values.pop("grad")
                run.finite(sum(values.values()))
                total_loss = sum(value for key, value in values.items() if key not in EXTRA)
                rate = n * args.batch / max(1e-9, time.perf_counter() - clock["mark"])
                memory = torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0.0
                timing = {f"ms.{k}": v for k, v in phases.read().items()} | {"ms.step": 1e3 * args.batch / max(rate, 1e-9)}
                run.log(kind="train", step=step, loss=total_loss, **{f"parts.{k}": v for k, v in values.items()},
                        grad=grad_norm, lr=opt.param_groups[0]["lr"], rate=rate, memory=memory, fresh=feed["fresh"],
                        **timing)
                phase = ("decaying" if decay_from is not None else "constant rate" if not args.warmdown
                         else f"decay from step {decay_start(args):,}")
                run.progress(step, args.steps, "step", f"loss {total_loss:.3f} · {rate:,.0f} samples/s · {phase}")
                sums, n, clock["mark"] = {}, 0, time.perf_counter()
            if time.perf_counter() - clock["sample"] >= SAMPLE_EVERY:
                show(batch)
            if step % args.eval_every == 0 or step == args.steps:
                checkpoint()
            elif step % args.save_every == 0:
                save()
    finally:
        if feed["stream"]:
            feed["stream"].close()
    (checkpoint if step == args.steps else save)()
    run.progress(step, args.steps, "step", f"Stopped at step {step:,}." if run.stopping else "Training finished.")


def train(root: Path, args: Params, resume: bool = False) -> None:
    if (read_json(root / "live.json") or {}).get("inference_only"):
        raise ValueError("This is an inference export. Use a new run name for training.")
    with Run(root, args, reset=LEGACY) as run:
        try:
            fit(run, args, resume)
        except Stopped:
            run.progress(0, args.steps, "step", "Stopped before training.")
        finally:
            shutil.rmtree(root / SETS, ignore_errors=True)


def main(argv=None):
    args = parse(argv)
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache / "torchinductor-plap"))
    root = Path(args.runs) / args.name
    params = P.from_namespace(Params, args, saved(read_json(root / "config.json") or {}))
    train(root, params, args.resume)


if __name__ == "__main__":
    main()
