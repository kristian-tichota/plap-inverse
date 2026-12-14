import fcntl
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import runs as R

DIR = "jobs"
PROGRESS = "KIT_JOB_PROGRESS"
NICE = "KIT_JOB_NICE"


@dataclass
class Job:
    """A command that a person runs on one run directory beside its trainer, such as an evaluation."""

    label: str
    command: Callable[[Path, dict], list[str]]
    help: str = ""
    cwd: Path | None = None
    env: dict = field(default_factory=dict)
    nice: int = 0
    grace: float = 10.0


class Stopped(Exception):
    """Raised by Progress.check after a stop request."""


class Progress:
    """Progress, ETA, heartbeat and graceful stop for a job program; inert outside a kit job."""

    def __init__(self, beat: float = 10.0):
        path = os.environ.get(PROGRESS)
        self.path = Path(path) if path else None
        self.state: dict = {}
        self.stopping = False
        self.lock = threading.Lock()
        self.first: tuple[float, int] | None = None
        if self.path is None:
            return
        signal.signal(signal.SIGTERM, self._stop)
        threading.Thread(target=self._beat, args=(beat,), daemon=True).start()

    def _stop(self, *_):
        self.stopping = True

    def _beat(self, every: float):
        while True:
            self._write()
            time.sleep(every)

    def _write(self):
        if self.path is None:
            return
        with self.lock:
            R.write_json(self.path, self.state | {"beat": time.time()})

    def update(self, done: int | None = None, total: int | None = None, unit: str | None = None,
               note: str | None = None, eta: float | None = None, parts: list[dict] | None = None) -> None:
        """Record progress and parts; without an eta, estimate one from this session's rate."""
        given = {"done": done, "total": total, "unit": unit, "note": note, "parts": parts}
        with self.lock:
            self.state |= {k: v for k, v in given.items() if v is not None}
            now, count = time.time(), self.state.get("done")
            if count is not None and self.first is None:
                self.first = (now, count)
            if eta is not None:
                self.state["eta"] = eta
            elif done is not None and self.first is not None and count > self.first[1]:
                rate = (count - self.first[1]) / max(now - self.first[0], 1e-9)
                self.state["eta"] = max(0.0, (self.state.get("total", count) - count) / rate)
        self._write()

    def check(self) -> None:
        """Raise Stopped when a stop was requested."""
        if self.stopping:
            raise Stopped


def files(d: Path, name: str) -> tuple[Path, Path, Path]:
    """Return the record, lock and console files of a job."""
    base = Path(d) / DIR
    return base / f"{name}.json", base / f"{name}.lock", base / f"{name}.txt"


def progress_file(d: Path, name: str) -> Path:
    return Path(d) / DIR / f"{name}.progress.json"


def held(lock: Path) -> bool:
    """Return whether a process holds the lock file."""
    try:
        fd = os.open(lock, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


def status(d: Path, name: str) -> dict:
    """Return the state of a job: idle, running, finished, failed, stopped or killed."""
    record, lock, _ = files(d, name)
    info = R.read_json(record) or {}
    progress = R.read_json(progress_file(d, name))
    if progress:
        info = info | dict(progress=progress)
    if held(lock):
        return info | dict(state="running")
    if info.get("state") == "running":
        return info | dict(state="killed")
    return info or dict(state="idle")


def start(d: Path, name: str, job: Job, body: dict | None = None) -> dict:
    """Start a job in its own session; refuse when it already runs."""
    record, lock, console = files(d, name)
    if held(lock):
        raise RuntimeError(f"job {name!r} already runs")
    record.parent.mkdir(exist_ok=True)
    argv = job.command(Path(d), body or {})
    env = os.environ | {k: str(v) for k, v in job.env.items()} | {PROGRESS: str(progress_file(d, name)), NICE: str(job.nice)}
    with open(console, "a") as out:
        out.write(f"== {time.strftime('%Y-%m-%d %H:%M:%S')} start {' '.join(argv)}\n")
    wrapper = [sys.executable, "-m", "kit.jobs", str(record), str(lock), str(console), *argv]
    subprocess.Popen(wrapper, cwd=job.cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    for _ in range(100):
        if held(lock):
            break
        time.sleep(0.02)
    return status(d, name)


def stop(d: Path, name: str, grace: float = 10.0) -> dict:
    """Send SIGTERM to the job's process group, then SIGKILL after `grace` seconds."""
    record, lock, _ = files(d, name)
    pid = (R.read_json(record) or {}).get("pid")
    if not pid or not held(lock):
        return status(d, name)
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return status(d, name)
    end = time.monotonic() + grace
    while held(lock) and time.monotonic() < end:
        time.sleep(0.05)
    if held(lock):
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        for _ in range(100):
            if not held(lock):
                break
            time.sleep(0.02)
    return status(d, name)


def _run(record: Path, lock: Path, console: Path, argv: list[str]) -> int:
    handle = open(lock, "a")
    end = time.monotonic() + 2.0
    while True:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            if time.monotonic() > end:
                return 3
            time.sleep(0.01)
    stopped = []
    signal.signal(signal.SIGTERM, lambda *_: stopped.append(True))
    signal.signal(signal.SIGINT, lambda *_: stopped.append(True))
    if int(os.environ.get(NICE, "0")):
        os.nice(int(os.environ[NICE]))
    info = dict(state="running", pid=os.getpid(), started=time.time(), command=argv)
    R.write_json(record, info)
    with open(console, "a") as out:
        try:
            child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        except OSError as error:
            out.write(f"{error}\n")
            R.write_json(record, info | dict(state="failed", code=None, ended=time.time(), error=str(error)))
            return 1
        code = child.wait()
        state = "stopped" if stopped else "finished" if code == 0 else "failed"
        out.write(f"== {time.strftime('%Y-%m-%d %H:%M:%S')} {state} (exit code {code})\n")
    R.write_json(record, info | dict(state=state, code=code, ended=time.time()))
    return 0


if __name__ == "__main__":
    sys.exit(_run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]))
