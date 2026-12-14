"""Load a release asset after checking it against the distributed manifest."""

import hashlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = "plap-model-v1.pt"
TESTS = "plap-tests-v1.pt"


def load(path: Path, name: str):
    manifest = (ROOT / "SHA256SUMS").read_text().splitlines()
    expected = {file: digest for digest, file in (row.split() for row in manifest)}
    if not path.is_file():
        raise SystemExit(f"Download {name} from the release and provide its path. Missing file {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected[name]:
            raise SystemExit(f"{path} does not match the checksum for {name}.")
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)
