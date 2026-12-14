"""Install the optional pretrained model as a local Playground run."""

import argparse
import shutil
import tempfile
from pathlib import Path

from assets import MODEL, load
from kit import write_json


def install(path, runs):
    dest = runs / "pretrained"
    if dest.exists():
        raise SystemExit(f"{dest} already exists. Choose a different --runs directory.")
    state = load(path, MODEL)
    runs.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=runs, prefix=".install-") as work:
        run = Path(work)
        shutil.copyfile(path, run / "state.pt")
        write_json(run / "config.json", state["config"])
        write_json(run / "live.json", {
            "inference_only": True, "message": "Pretrained model. Training history is available only for locally trained runs.",
            "done": state["step"], "total": state["step"], "unit": "step",
        })
        run.rename(dest)
    print(f"Installed {dest}. Select pretrained in the monitor and open Playground.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path, default=Path(MODEL))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    install(args.model, args.runs)
