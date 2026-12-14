import contextlib
import dataclasses
import fcntl
import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import runs as R

FOLDER = "backups"
TIERS = ((5, 100), (50, 1000), (500, None))
EVERY = 10_000
STEPS = ((1, 5), (5, 50), (25, None))


@dataclass(frozen=True)
class Spec:
    """Which run files a backup holds: hard-linked files, copied files and hard-linked trees."""

    linked: tuple[str, ...] = ()
    copied: tuple[str, ...] = (R.CONFIG,)
    trees: tuple[str, ...] = ()
    pattern: str = r"^u(\d+)$"
    tiers: tuple = field(default=TIERS)
    required: tuple[str, ...] = ()
    kept: tuple[str, ...] = ()
    locks: tuple[str, ...] = ()


def _walk(root: Path):
    """Yield files and symlinks below a folder without following symlinks."""
    stack = [root]
    while stack:
        with os.scandir(stack.pop()) as entries:
            for e in entries:
                if e.is_symlink() or e.is_file(follow_symlinks=False):
                    yield Path(e.path)
                elif e.is_dir(follow_symlinks=False):
                    stack.append(Path(e.path))


def _size(path: Path) -> int:
    return path.lstat().st_size


def _place(src: Path, dst: Path, link: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_symlink():
        os.symlink(os.readlink(src), dst)
    elif link:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    else:
        shutil.copy2(src, dst)


def _files(run: Path, spec: Spec):
    for name in spec.linked:
        if os.path.lexists(run / name):
            yield name, True
    for name in spec.copied:
        if os.path.lexists(run / name):
            yield name, False
    for tree in spec.trees:
        root = run / tree
        if root.is_dir() and not root.is_symlink():
            for path in sorted(_walk(root)):
                yield str(path.relative_to(run)), True


def unique(run: Path, name: str) -> str:
    """Return `name`, or `name-2`, `name-3`, ... when a backup of that name exists."""
    root, out, k = Path(run) / FOLDER, name, 1
    while os.path.lexists(root / out):
        k += 1
        out = f"{name}-{k}"
    return out


def backup(run: Path, name: str, spec: Spec) -> Path:
    """Write a backup of a run's checkpoint files under backups/<name>, published by one rename."""
    run = Path(run)
    root = run / FOLDER
    root.mkdir(exist_ok=True)
    part = root / f".{name}.part"
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir()
    for rel, link in _files(run, spec):
        _place(run / rel, part / rel, link)
    target = root / name
    if os.path.lexists(target):
        if re.match(spec.pattern, name):
            shutil.rmtree(part)
            return target
        target = root / unique(run, name)
    os.replace(part, target)
    return target


def _logged_update(d: Path) -> int | None:
    try:
        with open(d / R.LOG, "rb") as f:
            f.seek(max(0, f.seek(0, 2) - (1 << 16)))
            for line in reversed(f.read().splitlines()):
                if b'"update"' in line:
                    value = json.loads(line).get("update")
                    if isinstance(value, int):
                        return value
    except (OSError, ValueError):
        pass
    return None


def listing(run: Path, spec: Spec) -> list[dict]:
    """Return complete backups, newest first, with the update from the name or else from the backed-up log."""
    root = Path(run) / FOLDER
    if not root.is_dir():
        return []
    out = []
    for d in root.iterdir():
        if d.is_symlink() or not d.is_dir() or d.name.startswith(".") or not all(os.path.lexists(d / r) for r in spec.required):
            continue
        m = re.match(spec.pattern, d.name)
        files = list(_walk(d))
        stamp = (d / spec.required[0]).lstat().st_mtime if spec.required else d.lstat().st_mtime
        out.append(dict(name=d.name, numbered=bool(m), update=int(m.group(1)) if m else _logged_update(d),
                        time=stamp, files=len(files), bytes=sum(_size(p) for p in files)))
    return sorted(out, key=lambda b: -b["time"])


def prune(run: Path, update: int, spec: Spec, keep_newest: bool = True, unit: int = 1) -> list[str]:
    """Delete numbered backups that no tier keeps, counting in units; named backups and the newest are never pruned."""
    removed = []
    numbered = [b for b in listing(run, spec) if b["numbered"]]
    newest = max(numbered, key=lambda b: b["update"])["name"] if numbered and keep_newest else None
    for b in numbered:
        u = b["update"] // unit
        if b["name"] == newest:
            continue
        if any(u % every == 0 and (span is None or update // unit - u <= span) for every, span in spec.tiers):
            continue
        shutil.rmtree(Path(run) / FOLDER / b["name"], ignore_errors=True)
        removed.append(b["name"])
    return removed


def keep(run: Path, step: int, spec: Spec, every: int = EVERY) -> str | None:
    """Back up a checkpoint saved at a step once per `every` steps; numbered backups past the step become named."""
    run = Path(run)
    numbered = [b for b in listing(run, spec) if b["numbered"]]
    for b in numbered:
        if b["update"] > step:
            os.replace(run / FOLDER / b["name"], run / FOLDER / unique(run, f"abandoned-{b['name']}"))
    if step < every or any(every <= b["update"] <= step and b["update"] // every == step // every for b in numbered):
        return None
    name = backup(run, f"u{step}", spec).name
    prune(run, step, dataclasses.replace(spec, tiers=STEPS), unit=every)
    return name


def to_env(spec: Spec, every: int) -> str:
    return json.dumps(dataclasses.asdict(spec) | {"every": every})


def from_env(value: str) -> tuple[Spec, int]:
    raw = json.loads(value)
    every = int(raw.pop("every"))
    tuples = lambda v: tuple(tuples(x) for x in v) if isinstance(v, list) else v
    return Spec(**{k: tuples(v) for k, v in raw.items()}), every


def restore(run: Path, name: str, spec: Spec) -> Path:
    """Make a stopped run's backed-up files equal to a backup, after backing up the current ones; returns that copy."""
    run = Path(run)
    source = run / FOLDER / name
    if not source.is_dir():
        raise FileNotFoundError(f"no backup {name!r}")
    missing = [r for r in spec.required if not os.path.lexists(source / r)]
    if missing:
        raise FileNotFoundError(f"backup {name!r} lacks {', '.join(missing)}")
    with contextlib.ExitStack() as stack:
        for lock_name in (R.LOCK, *spec.locks):
            try:
                stack.enter_context(R._flock(run / lock_name))
            except R.Busy:
                raise R.Busy("the run is active; stop it before restoring") from None
        stamp = time.strftime("%Y%m%d-%H%M%S")
        before = backup(run, unique(run, f"before-restore-{stamp}"), spec)
        wanted = {str(p.relative_to(source)) for p in _walk(source)}
        for rel, _ in list(_files(run, spec)):
            if rel not in wanted and rel not in spec.kept:
                (run / rel).unlink(missing_ok=True)
        for rel in sorted(wanted):
            if rel in spec.kept:
                continue
            path, target = source / rel, run / rel
            if not path.is_symlink() and os.path.lexists(target) and not target.is_symlink() and os.path.samefile(path, target):
                continue
            tmp = target.parent / f".{target.name}.restore"
            tmp.unlink(missing_ok=True)
            _place(path, tmp, link=rel not in spec.copied)
            os.replace(tmp, target)
            tmp.unlink(missing_ok=True)
        row = dict(phase="restored", backup=name, before=before.name, update=_logged_update(source), t=round(time.time(), 3))
        if row["update"] is None:
            m = re.match(spec.pattern, name)
            row["update"] = int(m.group(1)) if m else None
        with open(run / R.LOG, "a") as log:
            log.write(json.dumps(row, separators=(",", ":")) + "\n")
        with open(run / R.CONSOLE, "a") as out:
            out.write(f"== {time.strftime('%Y-%m-%d %H:%M:%S')} restored backup {name}; the previous state is {before.name}\n")
    return before
