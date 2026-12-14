"""Export inference weights or synthetic evaluation data from a local run."""

import argparse
from dataclasses import fields
from pathlib import Path

import torch

from plap_inverse.params import Params

SCENARIOS = ("standard", "clean", "fine", "many", "wiggly", "cauchy",
             "loud", "interior", "p_out", "h_out", "brief")


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def inference(state):
    key = state.get("serve") or ("ema" if state.get("ema") else "model")
    if key not in {"model", "ema"}:
        raise ValueError(f"Unknown weight selection {key!r}")
    config = {f.name: state["config"][f.name] for f in fields(Params) if f.name in state["config"]}
    calibration = state.get("calibration") or {}
    return {
        "config": config,
        "step": state["step"],
        "serve": key,
        key: {name: t.detach().clone() for name, t in state[key].items()},
        "calibration": {k: calibration[k] for k in ("curve", "threshold", "range") if k in calibration},
        "inference_only": True,
    }


def observations(folder):
    result = {}
    for case in SCENARIOS:
        batch = read(folder / f"{case}.pt")
        result[case] = {k: batch[k].clone() for k in ("x", "v", "mask", "scale", "time", "facts")}
        result[case]["targets"] = {k: batch["targets"][k].clone()
                                   for k in ("field", "front", "h", "t", "fault")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--state", type=Path, help="Local state.pt")
    source.add_argument("--sets", type=Path, help="Directory of synthetic test batches")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = inference(read(args.state)) if args.state else observations(args.sets)
    with args.output.open("xb") as file:
        torch.save(payload, file)
