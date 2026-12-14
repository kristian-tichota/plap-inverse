"""Estimate p(x), h and t from a single snapshot, simulated or supplied as a CSV."""

import argparse
import csv
from pathlib import Path

import numpy as np
import plap
import torch

from plap_inverse.data import QUERY_X
from plap_inverse.playground import Playground


def example():
    # Until the front reaches 0.7, changing the exponent on its right has no effect.
    positions = np.arange(5, 200, 10)
    flat = plap.solve(3.0, 1.0, [0.01], cells=200)
    jump = plap.solve(([0.7], [3.0, 6.0]), 1.0, [0.01], cells=200)
    np.testing.assert_allclose(flat["u"], jump["u"], rtol=0, atol=1e-6)
    noise = np.random.default_rng(42).normal(0, 0.001, len(positions))
    return flat["x"][positions], flat["u"][0, positions] + noise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs", type=Path)
    parser.add_argument("--run", default="pretrained")
    parser.add_argument("--csv", type=Path, help="Input with columns x,u and a header")
    args = parser.parse_args()
    if args.csv:
        with args.csv.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows or not {"x", "u"} <= rows[0].keys():
            parser.error("Provide a CSV with an x,u header and at least one observation.")
        x, u = (np.array([float(row[k]) for row in rows]) for k in ("x", "u"))
    else:
        x, u = example()
    if not (np.isfinite(x).all() and np.isfinite(u).all()):
        parser.error("Use finite positions and measurements.")
    torch.set_num_threads(2)
    result = Playground(args.runs).predict(dict(run=args.run, x=x.tolist(), u=u.tolist()))
    print("quantity        lower      median       upper")
    for key in ("h", "t", "front"):
        values = np.asarray(result[key])
        if key in ("h", "t"):
            values = 10.0 ** values
        print(f"{key:10s}", *(f"{v:11.5g}" for v in values))
    for pos, values in zip(QUERY_X, result["field"], strict=True):
        print(f"p({pos:.4f}) ", *(f"{v:11.5g}" for v in values))


if __name__ == "__main__":
    main()
