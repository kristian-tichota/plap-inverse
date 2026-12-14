import contextlib
import faulthandler
import fcntl
import itertools
import json
import math
import numbers
import os
import signal
import socket
import sys
import threading
import time
import traceback
import weakref
from dataclasses import dataclass, field
from pathlib import Path

from . import params as P

CONFIG = "config.json"
PROCESS = "process.json"
LIVE = "live.json"
LOG = "log.jsonl"
CONSOLE = "console.txt"
CONTROL = "control.jsonl"
LOCK = "run.lock"
BACKUPS = "KIT_BACKUPS"
FINAL = ("finished", "stopped", "failed", "killed")
LOCK_WAIT = 2.0


def finite(value):
    """Replace non-finite floats with None, recursively, so that browsers can parse the JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


_seq = itertools.count()


def _part(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{next(_seq)}.part")


def write_json(path: Path, value) -> None:
    """Write JSON through a temporary file and an atomic rename."""
    path = Path(path)
    tmp = _part(path)
    tmp.write_text(json.dumps(finite(value), separators=(",", ":"), default=str))
    os.replace(tmp, path)


@contextlib.contextmanager
def atomic(path: Path, backups: int = 0):
    """Yield a temporary path that replaces `path` on success and keeps `backups` previous versions."""
    path = Path(path)
    tmp = _part(path)
    try:
        yield tmp
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _sync(tmp)
    for i in range(backups, 1, -1):
        older = path.with_name(f"{path.name}.{i - 1}")
        if older.exists():
            os.replace(older, path.with_name(f"{path.name}.{i}"))
    if backups and path.exists():
        first = path.with_name(f"{path.name}.1")
        first.unlink(missing_ok=True)
        os.link(path, first)
    os.replace(tmp, path)


def _sync(path: Path) -> None:
    with contextlib.suppress(OSError):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@contextlib.contextmanager
def atomic_group(*paths: Path):
    """Yield temporary paths for several files and replace them all only after every one was written."""
    tmps = {Path(p): _part(Path(p)) for p in paths}
    try:
        yield tmps
    except BaseException:
        for tmp in tmps.values():
            tmp.unlink(missing_ok=True)
        raise
    for tmp in tmps.values():
        _sync(tmp)
    for path, tmp in tmps.items():
        os.replace(tmp, path)


def lock_held(path: Path) -> bool:
    """Return whether a process holds the run lock, across process namespaces on the same kernel."""
    try:
        with open(path, "rb") as f:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return False
    except BlockingIOError:
        return True
    except OSError:
        return False


def _pidns() -> str | None:
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return None


def _start_time(pid: int) -> int | None:
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return None


def identity(pid: int | None = None) -> dict:
    """Return what identifies a process across restarts and process namespaces."""
    pid = pid or os.getpid()
    return dict(pid=pid, pidns=_pidns(), start_time=_start_time(pid), host=socket.gethostname())


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(") ", 1)[1][0] != "Z"
    except (OSError, IndexError):
        return False


def visible(record: dict) -> int | None:
    """Return the recorded pid when it is the same live process seen from this namespace, else None."""
    pid = record.get("pid")
    if not pid or not pid_alive(pid):
        return None
    if record.get("pidns"):
        if record["pidns"] != _pidns():
            return None
    elif record.get("host") and record["host"] != socket.gethostname():
        return None
    if record.get("start_time") is not None and record["start_time"] != _start_time(pid):
        return None
    return pid


def _flock(path: Path):
    handle = open(path, "a")
    end = time.monotonic() + LOCK_WAIT
    while True:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return handle
        except BlockingIOError:
            if time.monotonic() >= end:
                handle.close()
                raise Busy(f"another process holds {path}") from None
            time.sleep(0.02)


def request(run: Path, kind: str, **fields) -> dict:
    """Append a control request that the trainer applies at its next poll."""
    entry = dict(id=time.time_ns(), kind=kind, t=time.time(), **fields)
    with open(Path(run) / CONTROL, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def state(run: Path) -> str:
    """Return idle, starting, running, stopping, finished, stopped, failed, killed or lost."""
    run = Path(run)
    proc = read_json(run / PROCESS)
    if not proc:
        return "idle"
    if lock_held(run / LOCK):
        return "stopping" if proc.get("stopping") else "running"
    current = proc.get("state")
    if current in FINAL:
        return current
    if current == "starting" and time.time() - proc.get("started", 0) < 600 and (proc.get("pid") is None or visible(proc) or proc.get("pidns") != _pidns()):
        return "starting"
    return "lost"


def summary(run: Path) -> dict:
    """Return the state, live status and timestamps of a run directory."""
    run = Path(run)
    proc = read_json(run / PROCESS) or {}
    live = read_json(run / LIVE) or {}
    try:
        log = (run / LOG).stat()
        updated, size = log.st_mtime, log.st_size
    except OSError:
        updated, size = None, 0
    return dict(name=run.name, state=state(run), live=live, pid=proc.get("pid"), host=proc.get("host"),
                started=proc.get("started"), ended=proc.get("ended"), stopping=proc.get("stopping"),
                error=proc.get("error"), log_updated=updated, log_size=size)


@dataclass
class Poll:
    """Requests applied by one call of `Run.poll`."""

    save: bool = False
    stop: bool = False
    params: dict = field(default_factory=dict)
    rejected: dict = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.save or self.stop or bool(self.params)


class Busy(RuntimeError):
    """Raised when another trainer holds the run lock."""


_open_runs: "weakref.WeakSet[Run]" = weakref.WeakSet()


def _close_in_child() -> None:
    for run in list(_open_runs):
        run._child = True
        for handle in (run._lock, run._log):
            with contextlib.suppress(OSError, ValueError):
                handle.close()
    if _open_runs:
        with contextlib.suppress(ValueError, OSError):
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
    _open_runs.clear()


os.register_at_fork(after_in_child=_close_in_child)


class Run:
    """Trainer-side handle of a run directory: lock, process record, metrics, live status and control requests."""

    def __init__(self, path: Path, params=None, *, signals: bool | str = True, live_interval: float = 0.25,
                 max_nonfinite: int = 5, reset: tuple[str, ...] = (), config: dict | None = None,
                 record: dict | None = None, stop_signal: bool = False, keep_null: bool = False):
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = _flock(self.dir / LOCK)
        self._child = False
        self._mutex = threading.RLock()
        self.params = params
        self.config = config
        self.stopping = False
        self.started = time.time()
        self._interrupts = 0
        self._signals = signals
        self._keep_null = keep_null
        self._live: dict = {k: v for k, v in (read_json(self.dir / LIVE) or {}).items() if k not in reset}
        self._live.update(acked=None, events=[], state="running", started=self.started, error=None)
        self._live_at = 0.0
        self._live_interval = live_interval
        self._nonfinite = 0
        self._max_nonfinite = max_nonfinite
        launched = read_json(self.dir / PROCESS) or {}
        try:
            size = (self.dir / CONTROL).stat().st_size
        except OSError:
            size = 0
        offset = launched.get("control_offset") if launched.get("state") == "starting" else None
        self._offset = offset if isinstance(offset, int) and 0 <= offset <= size else size
        _terminate(self.dir / LOG)
        self._log = open(self.dir / LOG, "a")
        _open_runs.add(self)
        self._save_config()
        if signals:
            signal.signal(signal.SIGINT, self._interrupt)
            signal.signal(signal.SIGTERM, self._interrupt)
            with contextlib.suppress(ValueError, AttributeError, OSError):
                faulthandler.enable()
                faulthandler.register(signal.SIGUSR1, all_threads=True)
        write_json(self.dir / PROCESS, identity() | dict(state="running", started=self.started, argv=sys.argv, **(record or {})))
        self._stop_signal = stop_signal
        threading.Thread(target=self._watch, name="kit-control", daemon=True).start()
        self.live(force=True)

    def _watch(self) -> None:
        """Serve kill requests, and stop requests as SIGINT when `stop_signal` is set, independently of the step."""
        offset = self._offset
        while not self._log.closed and not self._child:
            time.sleep(0.25)
            try:
                size = (self.dir / CONTROL).stat().st_size
                if size <= offset:
                    continue
                with open(self.dir / CONTROL, "rb") as f:
                    f.seek(offset)
                    data = f.read(size - offset)
            except OSError:
                continue
            end = data.rfind(b"\n") + 1
            offset += end
            for line in data[:end].splitlines():
                try:
                    kind = json.loads(line).get("kind")
                except ValueError:
                    continue
                if kind == "kill":
                    with contextlib.suppress(OSError, ValueError):
                        faulthandler.dump_traceback(all_threads=True)
                    pid = os.getpid()
                    with contextlib.suppress(OSError):
                        if os.getpgid(0) == pid:
                            os.killpg(pid, signal.SIGKILL)
                    os.kill(pid, signal.SIGKILL)
                elif kind == "stop" and self._stop_signal:
                    os.kill(os.getpid(), signal.SIGINT)
                    return

    def _save_config(self, changes: dict | None = None) -> None:
        if self.config is not None:
            if changes:
                self.config = P.nest(P.flatten(self.config) | changes)
            write_json(self.dir / CONFIG, self.config)
        elif self.params is not None:
            write_json(self.dir / CONFIG, P.values(self.params))

    def _interrupt(self, *_) -> None:
        if self._child:
            raise KeyboardInterrupt
        self._interrupts += 1
        if self._signals == "interrupt":
            if self._interrupts == 1:
                self.request_stop("signal")
                raise KeyboardInterrupt
            return
        if self._interrupts > 1:
            raise KeyboardInterrupt
        self.request_stop("signal")

    def request_stop(self, source: str = "code") -> None:
        """Mark the run as stopping; the trainer saves and exits at its next poll."""
        with self._mutex:
            if not self.stopping and not self._child:
                self.stopping = True
                proc = read_json(self.dir / PROCESS) or {}
                write_json(self.dir / PROCESS, proc | dict(stopping=time.time()))
                self.event("stop", source=source)

    _stop = request_stop

    def event(self, kind: str, **fields) -> None:
        """Record a short event in the live status for the interface."""
        with self._mutex:
            events = self._live.setdefault("events", [])
            events.append(dict(kind=kind, t=time.time(), **fields))
            del events[:-20]
            self.live(force=True)

    def poll(self) -> Poll:
        """Read new control requests, apply live parameter changes and return what the trainer must do."""
        with self._mutex:
            return self._poll()

    def _poll(self) -> Poll:
        out = Poll(stop=self.stopping)
        path = self.dir / CONTROL
        try:
            size = path.stat().st_size
        except OSError:
            return out
        if size <= self._offset:
            self._offset = min(self._offset, size)
            return out
        with open(path, "rb") as f:
            f.seek(self._offset)
            data = f.read(size - self._offset)
        end = data.rfind(b"\n") + 1
        self._offset += end
        for line in data[:end].splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            kind = entry.get("kind")
            if kind == "stop":
                self.request_stop("request")
                out.stop = True
            elif kind == "save":
                out.save = True
            elif kind == "params" and self.params is not None:
                try:
                    changes = P.validate(type(self.params), entry.get("values", {}), running=True)
                    P.apply(self.params, changes)
                    out.params |= changes
                    self._save_config(changes)
                    self.event("params", values=changes)
                except P.Invalid as error:
                    out.rejected |= error.errors
                    self.event("params", rejected=error.errors)
            self._live["acked"] = entry.get("id")
        self.live(force=True)
        return out

    def log(self, **row) -> None:
        """Append one metrics row with a wall-clock time; non-finite values become null."""
        row = finite({k: _scalar(v) for k, v in row.items()})
        if not self._keep_null:
            row = {k: v for k, v in row.items() if v is not None}
        row.setdefault("t", round(time.time(), 3))
        line = json.dumps(row, separators=(",", ":"), default=str) + "\n"
        with self._mutex:
            self._log.write(line)
            self._log.flush()

    def truncate(self, step: float, kinds: tuple[str, ...] = ()) -> None:
        """Drop log rows after a step, and rows of `kinds` at it, in place; rows without a step stay."""
        with self._mutex, open(self.dir / LOG, "r+") as f:
            kept = []
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict) or not isinstance(row.get("step"), (int, float)) or row["step"] < step or (
                        row["step"] == step and row.get("kind") not in kinds):
                    kept.append(line if line.endswith("\n") else line + "\n")
            f.seek(0)
            f.writelines(kept)
            f.truncate()

    def live(self, force: bool = False, **fields) -> None:
        """Merge fields into the live status; writes are rate-limited unless forced."""
        if self._child:
            return
        with self._mutex:
            self._live.update(fields)
            now = time.time()
            if force or now - self._live_at >= self._live_interval:
                self._live["updated"] = now
                self._live["stopping"] = self.stopping
                write_json(self.dir / LIVE, self._live)
                self._live_at = now

    def progress(self, done: float, total: float | None = None, unit: str = "step", message: str | None = None,
                 force: bool = False, **fields) -> None:
        fields |= dict(done=done, total=total, unit=unit)
        if message is not None:
            fields["message"] = message
        self.live(force=force, **fields)

    def checkpoint(self, writers: dict, backup: str | tuple[str, ...] | None = None, spec=None, **fields) -> None:
        """Write checkpoint files together through `writers` (name -> fn(tmp_path)), then optionally back them up."""
        with atomic_group(*(self.dir / name for name in writers)) as tmps:
            for name, write in writers.items():
                write(tmps[self.dir / name])
        names = (backup,) if isinstance(backup, str) else tuple(backup or ())
        if names and spec is not None:
            from .backups import backup as save_backup

            for name in names:
                save_backup(self.dir, name, spec)
        self.saved(files=list(writers), backup=names[0] if len(names) == 1 else list(names) or None, **fields)

    def saved(self, **fields) -> None:
        """Record that a checkpoint was written; back it up when the supervisor asks for automatic backups."""
        with self._mutex:
            self._live["saved"] = dict(t=time.time(), **fields)
            self.event("saved", **fields)
        raw, step = os.environ.get(BACKUPS), fields.get("step", fields.get("update"))
        if not raw or self._child or fields.get("backup") or isinstance(step, bool) or not isinstance(step, numbers.Integral):
            return
        from . import backups as B

        try:
            spec, every = B.from_env(raw)
            name = B.keep(self.dir, int(step), spec, every)
        except (OSError, ValueError, TypeError) as error:
            self.event("backup", error=str(error), step=int(step))
            print(f"automatic backup failed: {error}", file=sys.stderr, flush=True)
            return
        if name:
            self.event("backup", name=name, step=int(step))

    def finite(self, *values: float) -> bool:
        """Return whether all values are finite; raise after `max_nonfinite` consecutive failures."""
        if all(math.isfinite(float(v)) for v in values):
            self._nonfinite = 0
            return True
        self._nonfinite += 1
        self.event("nonfinite", count=self._nonfinite)
        if self._nonfinite >= self._max_nonfinite:
            raise FloatingPointError(f"{self._nonfinite} consecutive non-finite values")
        return False

    def finish(self, final: str, error: str | None = None) -> None:
        if self._child:
            return
        with self._mutex:
            proc = read_json(self.dir / PROCESS) or {}
            write_json(self.dir / PROCESS, proc | dict(state=final, ended=time.time(), error=error))
            self._live.update(state=final, error=error)
            self.live(force=True)
            self._log.close()
            self._lock.close()
            _open_runs.discard(self)

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, kind, value, tb) -> bool:
        if kind is None:
            self.finish("stopped" if self.stopping else "finished")
            return False
        if issubclass(kind, KeyboardInterrupt):
            self.finish("stopped")
            return True
        self.finish("failed", "".join(traceback.format_exception_only(kind, value)).strip())
        traceback.print_exception(kind, value, tb)
        return False


def _terminate(path: Path) -> None:
    """End a torn last line left by a killed writer, so that appended rows start on their own line."""
    try:
        with open(path, "rb+") as f:
            if f.seek(0, 2) and (f.seek(-1, 2), f.read(1))[1] != b"\n":
                f.write(b"\n")
    except OSError:
        pass


def _scalar(value):
    if isinstance(value, tuple):
        return [_scalar(v) for v in value]
    if isinstance(value, (str, int, float, bool, list, dict)) or value is None:
        return value
    with contextlib.suppress(AttributeError, TypeError, ValueError):
        return value.item()
    return str(value)
