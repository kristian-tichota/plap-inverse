import argparse
from pathlib import Path

import torch

from kit import Job, Supervisor, Trainer, python, read_json
from kit import params as P
from kit import runs as R
from kit.backups import Spec
from kit.supervisor import Refused, Watchdog
from kit.web import Kit, serve

from .data import SERIES
from .model import growth
from .params import PRESETS, Params, saved
from .playground import Playground

STATIC = Path(__file__).parent / "static"
LOST = ("data", "baseline", "running")


def legacy(run: Path, summary: dict) -> dict:
    """Map the live status of runs trained before kit onto run states and progress fields."""
    live = summary.get("live") or {}
    status = live.get("status")
    if summary["state"] == "idle" and status:
        summary["state"] = "lost" if status in LOST else status
        live.setdefault("done", live.get("step"))
        live.setdefault("total", live.get("steps"))
        live.setdefault("unit", "step")
        live.setdefault("message", live.get("note"))
    return summary


def flat(row: dict) -> dict:
    """Flatten a log row, name its time t, read early constant-p metrics as p(x), and drop the joint term from old losses."""
    out = P.flatten(row)
    if "t" not in out and "time" in out:
        out["t"] = out.pop("time")
    for key in [k for k in out if k == "p" or k.endswith(".p")]:
        renamed = key[:-1] + "field"
        if renamed not in out:
            out[renamed] = out.pop(key)
    if isinstance(out.get("parts.joint"), (int, float)) and isinstance(out.get("loss"), (int, float)):
        total = sum(v for k, v in out.items() if k.startswith("parts.") and isinstance(v, (int, float)))
        if abs(out["loss"] - total) <= 1e-6 * max(1.0, abs(total)):
            out["loss"] -= out["parts.joint"]
    return out


def command(run: Path, config: dict) -> list[str]:
    if (read_json(run / R.LIVE) or {}).get("inference_only"):
        raise Refused("The pretrained model is for inference only. Create a new run to train.")
    flags = P.to_arguments(Params, saved(config))
    return python("plap_inverse.train", run.name, "--runs", str(run.parent.resolve()), "--resume", *flags)


def tool(module: str):
    return lambda run, body: python(module, run.name, "--runs", str(run.parent.resolve()))


JOBS = {
    "headroom": Job("Bank posterior", tool("plap_inverse.headroom"),
                    "Weights every stored training snapshot by its likelihood to get the posterior median, the "
                    "lowest expected error of any method, where enough snapshots fit; compares it with the latest "
                    "checkpoint. Needs about 4 GiB of GPU memory; the first run computes the posterior in about 15 "
                    "minutes and caches it for every run."),
    "compare": Job("Solver baselines", tool("plap_inverse.compare"),
                   "Runs the fit with free breaks without oracle knowledge, the posterior reference, the fit with the "
                   "true noise level on every single-snapshot test set and, last, the network checks on the latest "
                   "checkpoint, all with the solver in the loop on 6 CPU threads at low priority beside training, and writes "
                   "strong.json. Every finished snapshot is saved at once; Stop ends within seconds and loses at most "
                   "the snapshot in progress, and Continue resumes. Results that do not depend on the network are "
                   "cached for every run. The first full run takes hours.", nice=10, grace=60),
    "exact": Job("Reference posterior", tool("plap_inverse.exact"),
                 "Estimates a reference posterior on 64 snapshots per world: four constant-p worlds (grids over p, log t "
                 "and log h refined until the quantiles settle, from h and t stated to the noise level unknown) and two "
                 "one-jump worlds with h stated (a constant-p grid before the front reaches the break, importance "
                 "sampling over both exponents and the break after it). Scores the latest checkpoint told the same "
                 "facts and writes exact.json. Results that do not depend on the network are cached for every run. The "
                 "constant-p worlds take about 6 minutes, the one-jump worlds about 1 minute per snapshot, on 2 CPU "
                 "threads at low priority beside training.", nice=10, grace=30),
    "placement": Job("Sensor placement check", tool("plap_inverse.design"),
                     "Runs the sensor placement search on eight Sensor tiers snapshots with hidden truths at a low and a "
                     "high budget, places its purchases and those of random, even-grid and widest-band placement under "
                     "the true field, and writes placement.json. Needs about 2 GiB of GPU memory and takes a few minutes; "
                     "on 2 CPU threads it takes about 5 minutes."),
}


def check(params: Params, run: Path | None = None) -> dict[str, str]:
    """Reject heads that do not divide the width and network changes that a saved checkpoint cannot grow into."""
    if params.width % params.heads:
        return {"heads": "must divide the width"}
    if params.times % SERIES:
        return {"times": f"must be a multiple of {SERIES}"}
    state = run / "state.pt" if run is not None else None
    if state is None or not state.exists():
        return {}
    values = P.values(params)
    raw = read_json(run / R.CONFIG) or {}
    if "head" not in raw:
        values["head"] = saved(raw).get("head", values["head"])
    checkpoint = torch.load(state, map_location="cpu", mmap=True, weights_only=True)
    if checkpoint.get("inference_only"):
        return {"head": "The pretrained model has no optimizer state. Create a new run to train."}
    reason = growth(checkpoint["config"], values)
    return {"width": reason} if reason else {}


def app(runs: Path, watchdog: bool = False, play: Playground | None = None) -> Kit:
    trainer = Trainer(command=command, params=Params, exclusive=True, presets=PRESETS, check=check, summary=legacy,
                      backups=Spec(linked=("state.pt",), copied=(R.CONFIG, R.LOG)), jobs=JOBS)
    sup = Supervisor(Path(runs), trainer)
    if watchdog:
        Watchdog(sup).start()
    play = play or Playground(runs)
    return Kit("p(x) monitor", pages={"/": STATIC / "monitor.html"}, static=STATIC, project="plap", supervisor=sup, rows=flat,
               routes=play.routes(), topics=play.topics(), meta=play.meta())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Serve the training monitor and the playground.")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8086)
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for the playground networks")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    serve(app(Path(args.runs), watchdog=True), args.host, args.port, "Monitor")


if __name__ == "__main__":
    main()
