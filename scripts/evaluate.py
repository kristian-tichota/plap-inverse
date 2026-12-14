"""Evaluate the frozen network on the fixed synthetic snapshots."""

import argparse
import csv
import sys
from pathlib import Path

import torch

from assets import MODEL, TESTS, load
from plap_inverse import evaluate
from plap_inverse.model import FIELD, Network


def subset(batch, index, device):
    return {k: subset(v, index, device) if isinstance(v, dict) else v[index].to(device)
            for k, v in batch.items()}


@torch.inference_mode()
def measure(net, snapshots, curve, device, count):
    # Compute quantiles in small batches, then pool the individual site errors.
    # A median of batch medians would depend on the batch size.
    values = {k: [] for k in ("absolute", "field", "curve", "h", "t")}
    for start in range(0, count, 64):
        batch = subset(snapshots, slice(start, min(start + 64, count)), device)
        out, pred = evaluate.predict(net, batch, chunk=64)
        truth = batch["targets"]
        seen = evaluate.seen(truth)
        values["absolute"].append((pred["field"][..., 1] - truth["field"]).abs()[seen].cpu())
        u = evaluate.cdf(out["field"], FIELD, truth["field"])
        values["curve"].append(((u - 0.5).abs().amax(1) <= curve).cpu())
        for key in ("field", "h", "t"):
            axis = FIELD if key == "field" else net.axes[key]
            lo, hi = evaluate.band(out[key], axis, 0.90)
            inside = (lo <= truth[key]) & (truth[key] <= hi)
            values[key].append(inside[evaluate.kept(key, truth)].cpu())
    first = values["absolute"][:4]
    error = torch.cat(values.pop("absolute"))
    return [count, float(error.median()), float(torch.cat(first).median()),
            *(float(torch.cat(parts).float().mean()) for parts in values.values())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(MODEL))
    parser.add_argument("--tests", type=Path, default=Path(TESTS))
    parser.add_argument("--case", default="standard", help="Scenario name or all")
    parser.add_argument("--limit", type=int, help="Use only the first N snapshots")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use positive thread and snapshot counts.")
    torch.set_num_threads(args.threads)
    state = load(args.model, MODEL)
    batches = load(args.tests, TESTS)
    if args.case != "all" and args.case not in batches:
        parser.error("Choose all or one of " + ", ".join(batches))
    net = Network.load(state, device=args.device)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "n", "field_error", "field_first256", "field_cover",
                     "curve_cover", "h_cover", "t_cover"])
    for name in batches if args.case == "all" else [args.case]:
        data = batches[name]
        n = len(data["x"])
        count = min(n, args.limit or n)
        row = measure(net, data, state["calibration"]["curve"], args.device, count)
        writer.writerow([name, *row])
        sys.stdout.flush()


if __name__ == "__main__":
    main()
