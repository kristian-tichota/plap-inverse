"""Run two optimizer steps on a small bank, then evaluate and save the network."""

import argparse
from pathlib import Path

import torch

from plap_inverse.params import Params
from plap_inverse.train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run = args.runs / "example"
    if run.exists():
        parser.error(f"{run} already exists. Use --runs to choose another directory.")
    torch.set_num_threads(2)
    settings = Params(steps=2, batch=16, groups=2, warmup=1, log_every=1, save_every=2,
                      eval_every=2, compile=False, bank=32, others=16, times=16, test=16,
                      fit_count=4, width=32, depth=1, heads=2, threads=2, stream=0, head="physics")
    print("Solving the diffusion equation, training and evaluating a small network.", flush=True)
    train(run, settings)
    print(f"Saved {run / 'state.pt'}. Use this short run to check the installation.")


if __name__ == "__main__":
    main()
