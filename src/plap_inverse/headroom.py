import argparse
import math
import time
from pathlib import Path

import torch
from kit import atomic, read_json, write_json

from .data import GAUSSIAN, TRAIN, Bank, decode, observe, quantization
from .evaluate import Sorted, seen
from .model import EXTRA, FIELD, Network, quantiles
from .train import bank_key, observation_key

NAMES = ("h", "t", "front", "remaining")
BINS = ((1, 10), (10, 100), (100, math.inf))
SIGMAS = 24


def cases(runs: Path, device, draws: int, count: int = 2048) -> dict:
    """Return the Standard test fields with Gaussian noise in `draws` independent sample and noise draws."""
    test = Bank(**torch.load(runs / ".bank" / f"{bank_key(GAUSSIAN, count, 1, 10_000)}.pt")).to(device)
    rows = torch.arange(test.h.shape[0], device=device)
    parts = [observe(test, GAUSSIAN, len(rows), torch.Generator(device).manual_seed(20_000 + 1000 * d), rows)
             for d in range(draws)]
    out = {k: torch.cat([p[k] for p in parts]) for k in ("x", "v", "mask", "scale", "time")}
    out["targets"] = {k: torch.cat([p["targets"][k] for p in parts]) for k in parts[0]["targets"]}
    return out


class Posterior:
    """Posterior medians from every bank snapshot weighted by likelihood, with the noise level marginalized."""

    def __init__(self, bank: Bank, chunk: int = 1 << 18):
        bank = bank.latest()
        self.bank, self.chunk = bank, chunk
        self.times = bank.t.shape[1]
        self.cells = bank.cells
        self.flat = bank.u.view(-1, self.cells + 1)
        self.quant = quantization(bank.u)
        self.h = bank.h.repeat_interleave(self.times).float()
        device = bank.u.device
        lo, hi = math.log(GAUSSIAN.sigma[0]), math.log(GAUSSIAN.sigma[1])
        grid = torch.exp(torch.linspace(lo, hi, SIGMAS + 1, device=device)[:-1] + (hi - lo) / (2 * SIGMAS))
        self.sigma = torch.cat([torch.zeros(1, device=device), grid])
        prior = torch.cat([torch.tensor([GAUSSIAN.clean]), torch.full((SIGMAS,), (1 - GAUSSIAN.clean) / SIGMAS)])
        self.log_prior = prior.log().to(device)
        t, hit = bank.t.reshape(-1).double().cpu(), bank.hit.double().cpu().repeat_interleave(self.times)
        before = t < hit
        self.before = before.to(device)
        self.values = {"h": Sorted(torch.log10(bank.h.double().cpu()), device), "t": Sorted(torch.log10(t), device),
                       "front": Sorted(bank.front.reshape(-1).double().cpu(), device),
                       "remaining": Sorted(torch.log10((hit - t)[before].clamp_min(1e-300)), device),
                       "field": Sorted(bank.field[:, bank.query_cells()].double().cpu(), device)}

    def case(self, x: torch.Tensor, u: torch.Tensor, scale: torch.Tensor) -> tuple[float, torch.Tensor]:
        """Return the effective sample size and the medians of h, t, front, remaining and p at the query points."""
        n = len(x)
        cell = torch.clamp((x * self.cells).long(), max=self.cells - 1)
        w = x * self.cells - cell
        parts = []
        for s in range(0, self.flat.shape[0], self.chunk):
            f, h = self.flat[s:s + self.chunk], self.h[s:s + self.chunk]
            pred = (decode(f[:, cell]) * (1 - w) + decode(f[:, cell + 1]) * w) * h[:, None]
            ss = ((pred - u) ** 2).sum(1)
            var = (self.sigma[None] * h[:, None]) ** 2 + (self.quant * h[:, None]) ** 2
            ll = -0.5 * ss[:, None] / var - 0.5 * n * torch.log(2 * math.pi * var) + self.log_prior[None]
            parts.append(ll.logsumexp(1).double())
        logw = torch.cat(parts)
        ess = float(torch.exp(2 * logw.logsumexp(0) - (2 * logw).logsumexp(0)))
        weights = torch.exp(logw - logw.logsumexp(0))
        fields = weights.view(-1, self.times).sum(1)
        median = lambda name, by: self.values[name].quantiles(by, (0.5,))[..., 0]
        out = [median("h", fields) - torch.log10(scale.double()), median("t", weights), median("front", weights)]
        early = weights[self.before]
        out.append(median("remaining", early) if float(early.sum()) > 1e-12 else torch.tensor(math.nan, dtype=torch.float64))
        return ess, torch.cat([torch.stack([v.double().cpu() for v in out]), median("field", fields).cpu()])


def errors(medians: torch.Tensor, targets: dict) -> dict:
    """Absolute errors per case, the front only before arrival; p(x) as the mean over the query points behind the front."""
    out = {name: (medians[:, i] - targets[name]).abs() for i, name in enumerate(NAMES)}
    out["front"] = torch.where(targets["arrived"] < 0.5, out["front"], torch.nan)
    behind = seen(targets)
    diff = (medians[:, len(NAMES):] - targets["field"]).abs()
    out["field"] = torch.where(behind, diff, 0).sum(1) / behind.sum(1).clamp_min(1)
    return out


def network(state: dict, batch: dict, device) -> tuple[torch.Tensor, float]:
    """Return the network medians in the posterior layout and its mean loss without extra heads."""
    net = Network.load(state, device)
    meds, total, count = [], 0.0, batch["x"].shape[0]
    with torch.no_grad():
        for s in range(0, count, 512):
            sl = slice(s, s + 512)
            out = net(batch["x"][sl], batch["v"][sl], batch["mask"][sl], batch["scale"][sl], time=batch["time"][sl])
            parts = net.losses(out, {k: v[sl] for k, v in batch["targets"].items()})
            total += float(sum(value for key, value in parts.items() if key not in EXTRA)) * len(out["h"])
            scalars = [quantiles(out[name].float(), net.axes[name])[..., 1] for name in NAMES]
            meds.append(torch.cat([torch.stack(scalars, 1), quantiles(out["field"].float(), FIELD)[..., 1]], 1).double().cpu())
    return torch.cat(meds), total / count


def summarize(ess: torch.Tensor, post: dict, net: dict) -> list[dict]:
    rows = []
    for lo, hi in BINS:
        sel = (ess >= lo) & (ess < hi)
        mean = lambda e: {k: float(v[sel & torch.isfinite(v)].mean()) if (sel & torch.isfinite(v)).any() else None
                          for k, v in e.items()}
        rows.append(dict(lo=lo, hi=None if math.isinf(hi) else hi, count=int(sel.sum()), posterior=mean(post), network=mean(net)))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare a run's network with the posterior under the training bank.")
    parser.add_argument("name")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--draws", type=int, default=4, help="sample and noise draws of the 2,048 Standard snapshots")
    parser.add_argument("--memory", type=float, default=4.0, help="GPU memory cap in GiB")
    args = parser.parse_args(argv)
    runs, root = Path(args.runs), Path(args.runs) / args.name
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory * 2 ** 30 / total))
    report = root / "headroom.json"
    started = time.time()

    def publish(**fields):
        write_json(report, dict(started=started, updated=time.time(), draws=args.draws) | fields)

    publish(status="running", note="Loading the training bank.")
    batch = cases(runs, device, args.draws)
    count = batch["x"].shape[0]
    config = read_json(root / "config.json") or {}
    key = bank_key(TRAIN, config.get("bank", 131072), config.get("times", 32), config.get("seed", 0))
    cache = runs / ".headroom" / f"{key}-{observation_key(GAUSSIAN)}-{args.draws}-all.pt"
    cache.parent.mkdir(exist_ok=True)
    stored = torch.load(cache) if cache.exists() else {"ess": [], "medians": []}
    raw = torch.load(runs / ".bank" / f"{key}.pt", mmap=True)
    bank = Bank(**raw).to(device)
    if len(stored["ess"]) < count:
        posterior = Posterior(bank)
        for c in range(len(stored["ess"]), count):
            m = batch["mask"][c]
            ess, med = posterior.case(batch["x"][c][m], batch["v"][c][m] * batch["scale"][c], batch["scale"][c])
            stored["ess"].append(ess)
            stored["medians"].append(med)
            if (c + 1) % 256 == 0 or c + 1 == count:
                with atomic(cache) as tmp:
                    torch.save(stored, tmp)
                publish(status="running", done=c + 1, total=count, note=f"Posterior of snapshot {c + 1:,} of {count:,}.")
    publish(status="running", done=count, total=count, note="Evaluating the network.")
    ess = torch.tensor(stored["ess"])
    targets = {k: v.double().cpu() for k, v in batch["targets"].items()}
    state = torch.load(root / "state.pt", map_location=device)
    net_medians, test_loss = network(state, batch, device)
    train_batch = observe(bank, GAUSSIAN, count, torch.Generator(device).manual_seed(777))
    _, train_loss = network(state, train_batch, device)
    bins = summarize(ess, errors(torch.stack(stored["medians"]), targets), errors(net_medians, targets))
    publish(status="finished", step=state["step"], cases=count, bins=bins, loss=dict(train=train_loss, test=test_loss),
            note=f"Checkpoint of step {state['step']:,}.")


if __name__ == "__main__":
    main()
