import inspect
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import backups as B
from . import jobs as J
from . import params as P
from . import runs as R

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
ACTIVE = ("starting", "running", "stopping")
BRANCH = "branch.json"


class Refused(RuntimeError):
    """Raised when a run action is not allowed in the current state."""

    def __init__(self, message: str, status: int = 409, errors: dict | None = None):
        super().__init__(message)
        self.status, self.errors = status, errors


@dataclass
class Trainer:
    """How a project starts a trainer for a run directory."""

    command: Callable[[Path, dict], list[str]]
    params: type | None = None
    cwd: Path | None = None
    env: dict | Callable[[Path, dict], dict] = field(default_factory=dict)
    exclusive: bool = False
    presets: dict[str, dict] = field(default_factory=dict)
    is_run: Callable[[Path], bool] | None = None
    check: Callable[[object], dict[str, str]] | None = None
    start_args: Callable[[dict], list[str]] | None = None
    summary: Callable[[Path, dict], dict] | None = None
    backups: B.Spec | None = None
    backup_every: int | None = B.EVERY
    jobs: dict[str, J.Job] = field(default_factory=dict)


def python(module: str, *args: str) -> list[str]:
    """Return a command that runs a module with the current interpreter."""
    return [sys.executable, "-m", module, *args]


class Supervisor:
    """Starts, stops, saves and reconfigures runs below one directory."""

    kill_wait = 5.0
    kill_request_wait = 10.0

    def __init__(self, root: Path, trainer: Trainer):
        self.root = Path(root)
        self.trainer = trainer
        self.children: dict[str, subprocess.Popen] = {}
        self.pending: dict[str, dict] = {}
        self.watchdog: Watchdog | None = None

    def path(self, name: str) -> Path:
        if not NAME.match(name or ""):
            raise Refused(f"invalid run name {name!r}", 400)
        return self.root / name

    def existing(self, name: str) -> Path:
        d = self.path(name)
        if not d.is_dir():
            raise Refused(f"unknown run {name!r}", 404)
        return d

    def _reap(self) -> None:
        for name, proc in list(self.children.items()):
            if proc.poll() is not None:
                del self.children[name]

    def is_run(self, d: Path) -> bool:
        if self.trainer.is_run is not None:
            return self.trainer.is_run(d)
        return any((d / f).exists() for f in (R.CONFIG, R.PROCESS, R.LIVE, R.LOG))

    def runs(self) -> list[dict]:
        self._reap()
        if not self.root.is_dir():
            return []
        dirs = [d for d in self.root.iterdir() if d.is_dir() and NAME.match(d.name) and self.is_run(d)]
        out = [self.summary(d) for d in dirs]
        out.sort(key=lambda s: (s["state"] not in ACTIVE, -(s["log_updated"] or s["started"] or 0)))
        return out

    def summary(self, d: Path) -> dict:
        s = R.summary(d)
        if d.name in self.pending:
            s["pending"] = self.pending[d.name]
        if self.watchdog is not None:
            s["watchdog"] = self.watchdog.status(d.name)
        if self.trainer.jobs:
            s["jobs"] = {key: J.status(d, key) for key in self.trainer.jobs}
        return self.trainer.summary(d, s) if self.trainer.summary else s

    def job(self, name: str, key: str, verb: str, body: dict | None = None) -> dict:
        """Start or stop a job of a run."""
        d = self.existing(name)
        job = self.trainer.jobs.get(key)
        if job is None:
            raise Refused(f"unknown job {key!r}", 404)
        if verb == "start":
            try:
                J.start(d, key, job, body)
            except RuntimeError as error:
                raise Refused(str(error)) from None
        elif verb == "stop":
            J.stop(d, key, job.grace)
        else:
            raise Refused(f"unknown job action {verb!r}", 404)
        return self.summary(d)

    def info(self, name: str) -> dict:
        d = self.existing(name)
        return self.summary(d) | dict(config=R.read_json(d / R.CONFIG) or {})

    def schema(self) -> list[dict]:
        return P.schema(self.trainer.params) if self.trainer.params else []

    def create(self, name: str, values: dict | None = None, preset: str | None = None) -> dict:
        d = self.path(name)
        if d.exists():
            raise Refused(f"run {name!r} already exists")
        base = dict(self.trainer.presets.get(preset, {})) if preset else {}
        if preset and preset not in self.trainer.presets:
            raise Refused(f"unknown preset {preset!r}", 400)
        raw = P.nest(P.flatten(base) | P.flatten(values or {}))
        if self.trainer.params:
            try:
                raw = P.values(self._checked(P.build(self.trainer.params, raw), d))
            except P.Invalid as error:
                raise Refused(str(error), 400, error.errors) from error
        d.mkdir(parents=True)
        R.write_json(d / R.CONFIG, raw)
        return self.info(name)

    def branch(self, name: str, source: str, values: dict | None = None, restart: bool = False) -> dict:
        """Create a run from another run's restorable files and config; restart leaves the log and count behind."""
        src = self.existing(source)
        d = self.path(name)
        if d.exists():
            raise Refused(f"run {name!r} already exists")
        raw = P.nest(P.flatten(R.read_json(src / R.CONFIG) or {}) | P.flatten(values or {}))
        spec = self.trainer.backups or B.Spec(copied=(R.CONFIG, R.LOG))
        d.mkdir(parents=True)
        try:
            for file, link in B._files(src, spec):
                if restart and not link:
                    continue
                if link:
                    B._place(src / file, d / file, link)
                else:
                    shutil.copy2(src / file, d / file)
                if file == R.LOG and not link:
                    whole_lines(d / file)
            if self.trainer.params:
                raw = P.values(self._checked(P.build(self.trainer.params, raw), d))
            R.write_json(d / R.CONFIG, raw)
            R.write_json(d / BRANCH, dict(source=source, t=time.time(), **({"restart": True} if restart else {})))
        except P.Invalid as error:
            shutil.rmtree(d, ignore_errors=True)
            raise Refused(str(error), 400, error.errors) from error
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        note(d, f"branched from {source}{', counting from step 0' if restart else ''}")
        return self.info(name)

    def _checked(self, params, d: Path | None = None):
        check = self.trainer.check
        if check is None:
            return params
        errors = check(params, d) if len(inspect.signature(check).parameters) > 1 else check(params)
        if errors:
            raise P.Invalid(errors)
        return params

    def presets(self) -> dict[str, dict]:
        """Return each preset's full nested values."""
        if not self.trainer.params:
            return dict(self.trainer.presets)
        return {k: P.values(P.build(self.trainer.params, v)) for k, v in self.trainer.presets.items()}

    def start(self, name: str, extra: list[str] | None = None, body: dict | None = None) -> dict:
        d = self.existing(name)
        if body and self.trainer.start_args:
            try:
                extra = list(extra or []) + self.trainer.start_args(body)
            except ValueError as error:
                raise Refused(str(error), 400) from error
        current = R.state(d)
        if current in ACTIVE:
            raise Refused(f"run {name!r} is {current}")
        if self.trainer.exclusive:
            busy = [s["name"] for s in self.runs() if s["state"] in ACTIVE]
            if busy:
                raise Refused(f"run {busy[0]!r} is active; one run at a time")
        config = R.read_json(d / R.CONFIG) or {}
        cmd = self.trainer.command(d, config) + list(extra or [])
        note(d, "start " + " ".join(cmd[1:]))
        extra = self.trainer.env(d, config) if callable(self.trainer.env) else self.trainer.env
        env = {**os.environ, "PYTHONUNBUFFERED": "1", **extra}
        if self.trainer.backups is not None and self.trainer.backup_every:
            env[R.BACKUPS] = B.to_env(self.trainer.backups, self.trainer.backup_every)
        env = {k: v for k, v in env.items() if v is not None}
        try:
            offset = (d / R.CONTROL).stat().st_size
        except OSError:
            offset = 0
        self.pending.pop(name, None)
        R.write_json(d / R.PROCESS, dict(state="starting", started=time.time(), argv=cmd, control_offset=offset))
        with open(d / R.CONSOLE, "a") as out:
            proc = subprocess.Popen(cmd, cwd=self.trainer.cwd, stdout=out, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        self.children[name] = proc
        record = R.read_json(d / R.PROCESS) or {}
        if record.get("state") == "starting" and "pid" not in record:
            R.write_json(d / R.PROCESS, record | R.identity(proc.pid))
        return self.info(name)

    def _pid(self, d: Path) -> int | None:
        return R.visible(R.read_json(d / R.PROCESS) or {})

    def stop(self, name: str) -> dict:
        """Ask the trainer to save and stop after its current step."""
        return self._stop(name, restart=False)

    def _stop(self, name: str, restart: bool) -> dict:
        """Request a stop; SIGINT only reaches a trainer that has recorded itself."""
        d = self.existing(name)
        if not restart:
            self.pending.pop(name, None)
            if self.watchdog is not None:
                self.watchdog.pause(name)
        current = R.state(d)
        if current not in ACTIVE:
            raise Refused(f"run {name!r} is {current}")
        proc = R.read_json(d / R.PROCESS) or {}
        if proc.get("stopping"):
            return self.info(name)
        R.request(d, "stop")
        R.write_json(d / R.PROCESS, proc | dict(stopping=time.time()))
        pid = None if proc.get("state") == "starting" else self._pid(d)
        if pid:
            try:
                os.kill(pid, signal.SIGINT)
            except OSError:
                pass
        note(d, "stop requested")
        return self.info(name)

    def cancel(self, name: str) -> dict:
        """Drop a pending restart; the run stays stopped once its stop completes."""
        self.existing(name)
        if self.pending.pop(name, None) is None:
            raise Refused(f"run {name!r} has no pending restart")
        return self.info(name)

    def kill(self, name: str, grace: float = 0.5) -> dict:
        """Dump the trainer's stacks into its console, then kill its process group."""
        d = self.existing(name)
        self.pending.pop(name, None)
        if self.watchdog is not None and name not in self.watchdog.killed:
            self.watchdog.pause(name)
        if R.state(d) not in ACTIVE:
            raise Refused(f"run {name!r} is not active")
        pid = self._pid(d)
        note(d, "force stop: stacks follow")
        if pid is None:
            R.request(d, "kill")
        else:
            try:
                os.kill(pid, signal.SIGUSR1)
                time.sleep(grace)
                if os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGKILL)
                else:
                    os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        child = self.children.get(name)
        if child is not None:
            try:
                child.wait(5)
                self.children.pop(name, None)
            except subprocess.TimeoutExpired:
                pass
        end = time.time() + (self.kill_wait if pid else self.kill_request_wait)
        while time.time() < end and R.lock_held(d / R.LOCK):
            time.sleep(0.05)
        if R.lock_held(d / R.LOCK):
            raise Refused("the trainer did not exit; it may be stuck in the GPU driver", 504)
        proc = R.read_json(d / R.PROCESS) or {}
        R.write_json(d / R.PROCESS, proc | dict(state="killed", ended=time.time()))
        return self.info(name)

    def save(self, name: str) -> dict:
        d = self.existing(name)
        if R.state(d) not in ("running", "stopping"):
            raise Refused(f"run {name!r} is not running")
        R.request(d, "save")
        return self.info(name)

    def configure(self, name: str, changes: dict) -> dict:
        """Apply parameter changes: live fields reach a running trainer, all fields apply to a stopped run."""
        d = self.existing(name)
        running = R.state(d) in ACTIVE
        if self.trainer.params is None:
            raise Refused("this project declares no parameters", 400)
        try:
            clean = P.validate(self.trainer.params, changes, running=running)
        except P.Invalid as error:
            raise Refused(str(error), 400, error.errors) from error
        if running:
            R.request(d, "params", values=P.nest(clean))
        else:
            merged = P.nest(P.flatten(R.read_json(d / R.CONFIG) or {}) | clean)
            try:
                self._checked(P.build(self.trainer.params, merged), d)
            except P.Invalid as error:
                raise Refused(str(error), 400, error.errors) from error
            R.write_json(d / R.CONFIG, merged)
        return self.info(name) | dict(applied=clean, pending=running)

    def restart(self, name: str, changes: dict) -> dict:
        """Stop an active run, apply restart-only changes once it has stopped, and start it again."""
        d = self.existing(name)
        if self.trainer.params is None:
            raise Refused("this project declares no parameters", 400)
        if R.state(d) not in ACTIVE:
            return self.configure(name, changes)
        try:
            clean = P.validate(self.trainer.params, changes)
            merged = P.nest(P.flatten(R.read_json(d / R.CONFIG) or {}) | clean)
            self._checked(P.build(self.trainer.params, merged), d)
        except P.Invalid as error:
            raise Refused(str(error), 400, error.errors) from error
        self._stop(name, restart=True)
        self.pending[name] = clean

        def finish() -> None:
            end = time.time() + 3600
            while time.time() < end and R.state(d) in ACTIVE:
                time.sleep(0.5)
            changes = self.pending.pop(name, None)
            if changes is None or R.state(d) in ACTIVE:
                return
            config = P.flatten(R.read_json(d / R.CONFIG) or {})
            R.write_json(d / R.CONFIG, P.nest(config | changes))
            note(d, "restart with " + ", ".join(f"{k}={v}" for k, v in changes.items()))
            self.start(name)

        threading.Thread(target=finish, daemon=True).start()
        return self.info(name) | dict(applied=clean, pending=True)

    def _spec(self) -> B.Spec:
        if self.trainer.backups is None:
            raise Refused("this project keeps no backups", 404)
        return self.trainer.backups

    def backups(self, name: str) -> list[dict]:
        return B.listing(self.existing(name), self._spec())

    def backup(self, name: str) -> dict:
        """Back up a stopped run now; an active run gets a save request instead."""
        d = self.existing(name)
        spec = self._spec()
        if R.state(d) in ACTIVE:
            R.request(d, "save")
            return dict(requested=True)
        path = B.backup(d, B.unique(d, "manual-" + time.strftime("%Y%m%d-%H%M%S")), spec)
        note(d, f"backup {path.name}")
        return dict(name=path.name)

    def restore(self, name: str, backup: str) -> dict:
        d = self.existing(name)
        if R.state(d) in ACTIVE:
            raise Refused(f"run {name!r} is active; stop it before restoring")
        if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", backup or ""):
            raise Refused(f"invalid backup {backup!r}", 400)
        try:
            B.restore(d, backup, self._spec())
        except FileNotFoundError as error:
            raise Refused(str(error), 404) from error
        except R.Busy as error:
            raise Refused(str(error)) from error
        return self.info(name) | dict(restored=backup)

    def delete(self, name: str) -> dict:
        """Move a run that is not active into the trash directory."""
        d = self.existing(name)
        self.pending.pop(name, None)
        current = R.state(d)
        if current in ACTIVE:
            raise Refused(f"run {name!r} is {current}")
        busy = [key for key in self.trainer.jobs if J.status(d, key)["state"] == "running"]
        if busy:
            raise Refused(f"run {name!r} has running jobs: {', '.join(busy)}")
        trash = self.root / ".trash"
        trash.mkdir(exist_ok=True)
        target = trash / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
        shutil.move(d, target)
        return dict(name=name, trash=str(target))


def whole_lines(path: Path, chunk: int = 1 << 16) -> None:
    """Truncate a file after its last newline when its last line is incomplete."""
    with open(path, "rb+") as f:
        end = pos = f.seek(0, os.SEEK_END)
        while pos > 0:
            start = max(0, pos - chunk)
            f.seek(start)
            block = f.read(pos - start)
            if pos == end and block.endswith(b"\n"):
                return
            cut = block.rfind(b"\n")
            if cut >= 0:
                f.truncate(start + cut + 1)
                return
            pos = start
        f.truncate(0)


def note(d: Path, text: str) -> None:
    """Append a marked line to the run console."""
    with open(d / R.CONSOLE, "a") as out:
        out.write(f"== {time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")


class Watchdog:
    """Restarts failed, lost or hung runs with exponential backoff; a run is watched once it was seen running."""

    def __init__(self, supervisor: Supervisor, *, file: str = "watchdog.json", poll: float = 10.0, delay: float = 30.0,
                 stable: float = 600.0, limit: int = 5, hung: float | None = 1800.0, progress: tuple[str, ...] = (R.LOG, R.LIVE),
                 restart: tuple[str, ...] = ("failed", "lost"), waits: Callable[[str], float] | None = None):
        self.sup, self.path = supervisor, supervisor.root / file
        self.waits = waits
        self.poll, self.delay, self.stable, self.limit, self.hung = poll, delay, stable, limit, hung
        self.progress, self.restart_states = progress, restart
        self.armed: dict[str, float] = {}
        self.quick: dict[str, int] = {}
        self.due: dict[str, float] = {}
        self.notes: dict[str, str] = {}
        self.killed: set[str] = set()
        self.tried: dict[str, float] = {}
        self._off_cache: tuple = (None, set())
        supervisor.watchdog = self

    def _off(self) -> set[str]:
        try:
            st = self.path.stat()
            key = (st.st_mtime_ns, st.st_size)
        except OSError:
            key = None
        if key != self._off_cache[0]:
            self._off_cache = (key, set((R.read_json(self.path) or {}).get("off", [])))
        return self._off_cache[1]

    def set(self, name: str, on: bool) -> dict:
        off = self._off()
        (off.discard if on else off.add)(name)
        R.write_json(self.path, dict(off=sorted(off)))
        if not on:
            self.armed.pop(name, None)
            self.due.pop(name, None)
        return self.status(name)

    def pause(self, name: str) -> None:
        """Forget a run until it is seen running again, after a person stopped or killed it."""
        self.armed.pop(name, None)
        self.due.pop(name, None)

    def status(self, name: str) -> dict:
        return dict(on=name not in self._off(), armed=name in self.armed, restarts=self.quick.get(name, 0),
                    due=self.due.get(name), note=self.notes.get(name))

    def _last_progress(self, d: Path) -> float:
        times = []
        for f in self.progress:
            try:
                times.append((d / f).stat().st_mtime)
            except OSError:
                pass
        return max(times, default=0.0)

    def check(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        off = self._off()
        for s in self.sup.runs():
            name, state = s["name"], s["state"]
            d = self.sup.root / name
            if name in off:
                continue
            if state in ("running", "starting"):
                if name not in self.armed:
                    self.armed[name] = now
                elif now - self.armed[name] > self.stable:
                    self.quick[name] = 0
                idle = now - max(self._last_progress(d), self.armed[name]) - (self.waits(name) if self.waits else 0.0)
                if state == "running" and self.hung and idle > self.hung and now - self.tried.get(name, 0) > self.hung:
                    self.tried[name] = now
                    self.notes[name] = f"no progress for {self.hung:.0f} s; killed"
                    note(d, "watchdog: " + self.notes[name])
                    self.killed.add(name)
                    try:
                        self.sup.kill(name, grace=1.0)
                    except Refused as error:
                        self.notes[name] = f"hung but not killable: {error}"
                        note(d, "watchdog: " + self.notes[name])
                continue
            if name not in self.armed:
                continue
            restartable = state in self.restart_states or (state == "killed" and name in self.killed)
            if not restartable:
                self.armed.pop(name, None)
                continue
            if name not in self.due:
                if now - self.armed[name] < self.stable:
                    self.quick[name] = self.quick.get(name, 0) + 1
                if self.quick.get(name, 0) > self.limit:
                    self.notes[name] = f"gave up after {self.limit} quick failures"
                    note(d, "watchdog: " + self.notes[name])
                    self.armed.pop(name, None)
                    continue
                self.due[name] = now + self.delay * 2 ** max(0, self.quick.get(name, 0) - 1)
                self.notes[name] = f"{state}; restart scheduled"
            if now >= self.due[name]:
                self.due.pop(name)
                self.killed.discard(name)
                try:
                    self.sup.start(name)
                    self.armed[name] = now
                    self.notes[name] = f"restarted after {state}"
                    note(d, "watchdog: " + self.notes[name])
                except Refused as error:
                    self.notes[name] = f"restart refused: {error}"

    def start(self) -> threading.Thread:
        def loop() -> None:
            while True:
                try:
                    self.check()
                except Exception as error:
                    print(f"watchdog: {error}", flush=True)
                time.sleep(self.poll)

        thread = threading.Thread(target=loop, name="kit-watchdog", daemon=True)
        thread.start()
        return thread
