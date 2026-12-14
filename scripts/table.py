"""Fit the latest observation by searching a bank of numerical solutions."""

import argparse
from pathlib import Path

import torch

from assets import TESTS, load
from plap_inverse import data, evaluate, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests", type=Path, default=Path(TESTS))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--case", default="standard")
    parser.add_argument("--fields", type=int, default=131072)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    batches = load(args.tests, TESTS)
    if args.case not in batches:
        parser.error("Choose one of " + ", ".join(batches))
    if min(args.fields, args.count, args.threads) < 1:
        parser.error("Use positive counts.")
    torch.set_num_threads(args.threads)
    bank = train.cached_bank(args.runs, data.TRAIN, args.fields, 32, 20261213, args.threads,
                             lambda *args: print(args[-1], flush=True), "the comparison bank")
    estimate, targets, _ = evaluate.table_fit(bank, batches[args.case], args.count, chunk=32768)
    error = (estimate["field"] - targets["field"]).abs()[evaluate.seen(targets)]
    print(f'{args.case}, {len(targets["field"])} snapshots, median field error {error.median().item():.6f}')


if __name__ == "__main__":
    main()
