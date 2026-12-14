import asyncio
import contextlib
import inspect
import json
import os
import re
import socket
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import BaseRoute, Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from . import runs as R
from . import system
from .runs import finite
from .supervisor import NAME, Refused, Supervisor

STATIC = Path(__file__).parent / "static"
TICK = 1 / 60
CHUNK = 1 << 20
TAIL = 1 << 16
FILE = re.compile(r"^(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:jsonl|json|txt|log)$")


def dumps(value) -> str:
    try:
        return json.dumps(value, separators=(",", ":"), allow_nan=False, default=str)
    except ValueError:
        return json.dumps(finite(value), separators=(",", ":"), default=str)


class Topic:
    """A subscription that produces a message when its source changes."""

    interval = 0.0

    def __init__(self, id: str):
        self.id = id
        self.due = 0.0

    def poll(self) -> str | None:
        raise NotImplementedError

    def close(self) -> None:
        """Release resources when the subscription ends."""


class Rows(Topic):
    """Appended JSON lines of a file, starting at a byte offset."""

    def __init__(self, id: str, path: Path, offset: int = 0, drop: tuple[str, ...] = (), map: Callable[[dict], dict | None] | None = None):
        super().__init__(id)
        self.path, self.offset, self.drop, self.map = path, max(0, int(offset)), tuple(drop), map
        self.started = False

    def poll(self) -> str | None:
        try:
            size = self.path.stat().st_size
        except OSError:
            size = 0
        reset = size < self.offset
        if reset:
            self.offset = 0
        if size == self.offset:
            if self.started and not reset:
                return None
            self.started = True
            return dumps(dict(topic=self.id, kind="rows", offset=self.offset, reset=reset, rows=[], more=False))
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            data = f.read(min(CHUNK, size - self.offset))
        end = data.rfind(b"\n") + 1
        if end == 0:
            return None
        start, self.offset = self.offset, self.offset + end
        lines = []
        rewrite = bool(self.drop or self.map)
        for ln in data[:end].split(b"\n"):
            if not ln.startswith(b"{"):
                continue
            try:
                row = json.loads(ln)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            if not rewrite and b"NaN" not in ln and b"Infinity" not in ln:
                lines.append(ln)
                continue
            for key in self.drop:
                row.pop(key, None)
            if self.map is not None:
                row = self.map(row)
                if row is None:
                    continue
            lines.append(dumps(row).encode())
        self.started = True
        more = self.offset < size
        head = dumps(dict(topic=self.id, kind="rows", start=start, offset=self.offset, reset=reset, more=more))[:-1]
        return head + ',"rows":[' + b",".join(lines).decode(errors="replace") + "]}"


class Text(Topic):
    """The tail of a text file followed by appended text."""

    def __init__(self, id: str, path: Path, tail: int = TAIL):
        super().__init__(id)
        self.path, self.tail, self.offset = path, tail, None

    def poll(self) -> str | None:
        try:
            size = self.path.stat().st_size
        except OSError:
            size = 0
        reset = self.offset is None or size < self.offset
        if reset:
            self.offset = max(0, size - self.tail)
        elif size == self.offset:
            return None
        if size == self.offset:
            return dumps(dict(topic=self.id, kind="text", reset=True, text=""))
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            data = f.read(min(CHUNK, size - self.offset))
        self.offset += len(data)
        return dumps(dict(topic=self.id, kind="text", reset=reset, text=data.decode(errors="replace")))


class Json(Topic):
    """A JSON file, sent whenever its modification time or size changes."""

    def __init__(self, id: str, path: Path):
        super().__init__(id)
        self.path, self.key = path, None

    def poll(self) -> str | None:
        try:
            st = self.path.stat()
            key = (st.st_mtime_ns, st.st_size)
        except OSError:
            key = None
        if key == self.key and self.key is not None:
            return None
        if key is None and self.key == "missing":
            return None
        self.key = key or "missing"
        return dumps(dict(topic=self.id, kind="json", value=R.read_json(self.path)))


class Last(Topic):
    """The value of one key in the last row of a JSON-lines file that holds it."""

    def __init__(self, id: str, path: Path, key: str, window: int = 1 << 22):
        super().__init__(id)
        self.path, self.key, self.window, self.stat, self.sent = path, key, window, None, None

    def poll(self) -> str | None:
        try:
            st = self.path.stat()
            stat = (st.st_mtime_ns, st.st_size)
        except OSError:
            stat = None
        if stat == self.stat and self.sent is not None:
            return None
        self.stat = stat
        value, needle = None, f'"{self.key}"'.encode()
        if stat is not None:
            with open(self.path, "rb") as f:
                f.seek(max(0, stat[1] - self.window))
                for line in reversed(f.read().split(b"\n")):
                    if needle in line:
                        try:
                            value = json.loads(line).get(self.key)
                            break
                        except ValueError:
                            continue
        text = dumps(value)
        if text == self.sent:
            return None
        self.sent = text
        return f'{{"topic":{dumps(self.id)},"kind":"json","value":{text}}}'


class Call(Topic):
    """The result of a function, sampled at an interval and sent when it changes."""

    def __init__(self, id: str, fn: Callable[[], object], interval: float = 0.5, thread: bool = False):
        super().__init__(id)
        self.fn, self.interval, self.last, self.thread, self.task = fn, interval, None, thread, None

    def _message(self, text: str) -> str | None:
        if text == self.last:
            return None
        self.last = text
        return f'{{"topic":{dumps(self.id)},"kind":"json","value":{text}}}'

    def poll(self):
        if not self.thread:
            return self._message(_shared(self.fn, self.interval, lambda: dumps(self.fn())))
        if self.task is None:
            self.task = asyncio.ensure_future(run_in_threadpool(_shared, self.fn, self.interval, lambda: dumps(self.fn())))
            self.due = 0.0
            return None
        if not self.task.done():
            self.due = 0.0
            return None
        task, self.task = self.task, None
        return self._message(task.result())

    def close(self) -> None:
        if self.task is not None:
            self.task.cancel()


_cache: dict = {}


def _shared(fn, interval: float, compute):
    """Compute a topic value once per interval for every connection that follows the same function."""
    now = time.monotonic()
    hit = _cache.get(fn)
    if hit and now - hit[0] < interval * 0.9:
        return hit[1]
    value = compute()
    _cache[fn] = (now, value)
    return value


class Channel:
    """A JSON socket used as `async with Channel(ws)`: accepts, answers pings, closes cleanly."""

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.inbox: asyncio.Queue[dict | None] = asyncio.Queue()
        self.reader: asyncio.Task | None = None

    async def __aenter__(self) -> "Channel":
        await self.ws.accept()
        self.reader = asyncio.create_task(self._read())
        return self

    async def __aexit__(self, kind, error, trace) -> bool:
        gone = kind is None or issubclass(kind, WebSocketDisconnect) or self.ws.client_state != WebSocketState.CONNECTED
        self.reader.cancel()
        await self.close(1000 if gone else 1011)
        return gone

    async def _read(self) -> None:
        try:
            while True:
                data = await self.ws.receive()
                if data["type"] == "websocket.disconnect":
                    break
                try:
                    message = json.loads(data.get("text") or data.get("bytes") or b"")
                except ValueError:
                    continue
                if not isinstance(message, dict):
                    continue
                if "ping" in message:
                    await self.send(dict(kind="pong", ping=message["ping"], t=time.time()))
                else:
                    self.inbox.put_nowait(message)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            self.inbox.put_nowait(None)

    async def messages(self, timeout: float | Callable[[], float | None] | None = None) -> AsyncIterator[dict | None]:
        """Yield decoded messages; with a timeout, None first and whenever it passes quietly."""
        if timeout is not None:
            yield None
        while True:
            try:
                message = await asyncio.wait_for(self.inbox.get(), timeout() if callable(timeout) else timeout)
            except TimeoutError:
                yield None
                continue
            if message is None:
                self.inbox.put_nowait(None)
                return
            yield message

    async def send(self, message) -> None:
        """Send a JSON value, or text that is already JSON."""
        await self.ws.send_text(message if isinstance(message, str) else dumps(message))

    async def close(self, code: int = 1000, reason: str = "") -> None:
        """Close the socket unless either side has closed it already."""
        if self.ws.application_state == self.ws.client_state == WebSocketState.CONNECTED:
            with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                await self.ws.close(code, reason)


class Kit:
    """Shared web application: pages, static assets, the run API and the live socket."""

    def __init__(self, title: str, *, pages: dict[str, Path], static: Path | None = None,
                 supervisor: Supervisor | None = None, runs: Path | None = None, project: str | None = None,
                 routes: list[BaseRoute] | None = None, topics: dict[str, Callable[[dict], Topic]] | None = None,
                 meta: dict | None = None, rows: Callable[[dict], dict | None] | None = None,
                 exception_handlers: dict | None = None):
        self.title, self.project = title, project or title
        self.pages, self.static, self.supervisor = dict(pages), static, supervisor
        self.runs = Path(runs) if runs is not None else supervisor.root if supervisor else None
        self.extra = meta or {}
        self.topics: dict[str, Callable[[dict], Topic]] = dict(
            system=lambda m: Call(m["id"], system.stats, 1.0),
            gpu=lambda m: Call(m["id"], system.history.read, system.history.period / 2))
        self.topics |= dict(
            log=lambda m: Rows(m["id"], self.file(m, "log.jsonl"), m.get("offset", 0), tuple(m.get("drop", ())), rows),
            text=lambda m: Text(m["id"], self.file(m, "console.txt"), int(m.get("tail", TAIL))),
            json=lambda m: Json(m["id"], self.file(m, "live.json")),
            last=lambda m: Last(m["id"], self.file(m, "log.jsonl"), str(m["key"])),
        )
        if supervisor is not None:
            self.topics["runs"] = lambda m: Call(m["id"], supervisor.runs, 0.25)
        self.topics |= topics or {}
        table = [Route(path, self._page(file), methods=["GET"]) for path, file in self.pages.items()]
        table += [Route("/favicon.ico", lambda r: FileResponse(STATIC / "favicon.svg", media_type="image/svg+xml")),
                  Route("/api/meta", self.meta), Route("/api/file", self.read_file), WebSocketRoute("/api/live", self.live)]
        table.append(Route("/api/system", lambda r: JSONResponse(system.stats())))
        if supervisor is not None:
            table += self._run_routes()
        table += routes or []
        table += [Mount("/kit", StaticFiles(directory=STATIC), name="kit")]
        if static is not None:
            table.append(Mount("/static", StaticFiles(directory=static), name="static"))
        self.app = Starlette(routes=table, middleware=[Middleware(Guard), Middleware(Revalidate)],
                             exception_handlers={Refused: self._refused, **(exception_handlers or {})})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self.app(scope, receive, send)

    @staticmethod
    async def _refused(request: Request, error: Refused) -> JSONResponse:
        return JSONResponse(dict(error=str(error), errors=error.errors), error.status)

    def _page(self, file: Path):
        async def page(request: Request) -> Response:
            return FileResponse(file, headers={"Cache-Control": "no-cache"})
        return page

    def file(self, message: dict, default: str | None = None) -> Path:
        """Resolve a file of a run directory named in a request."""
        if self.runs is None:
            raise Refused("this application has no runs", 404)
        name = message.get("file") or default or ""
        run = message.get("run")
        if not FILE.match(name) or ".." in name.split("/"):
            raise Refused(f"invalid file {name!r}", 400)
        if not NAME.match(str(run or "")):
            raise Refused(f"invalid run name {run!r}", 400)
        base = self.supervisor.existing(run) if self.supervisor else self.runs / str(run)
        path = (base / name).resolve()
        if base.resolve() not in path.parents:
            raise Refused(f"invalid file {name!r}", 400)
        return path

    async def meta(self, request: Request) -> JSONResponse:
        out = dict(title=self.title, project=self.project, pages=list(self.pages), **self.extra)
        if self.supervisor is not None:
            values = self.supervisor.presets()
            out |= dict(schema=self.supervisor.schema(), presets=list(values), preset_values=values,
                        backups=self.supervisor.trainer.backups is not None,
                        backup_every=self.supervisor.trainer.backup_every if self.supervisor.trainer.backups is not None else None,
                        watchdog=self.supervisor.watchdog is not None,
                        jobs=[dict(name=k, label=j.label, help=j.help, grace=j.grace)
                                  for k, j in self.supervisor.trainer.jobs.items()])
        return JSONResponse(out)

    async def read_file(self, request: Request) -> Response:
        path = self.file(dict(request.query_params))
        if not path.is_file():
            return JSONResponse(None, 404)
        return FileResponse(path, headers={"Cache-Control": "no-cache"})

    def _run_routes(self) -> list[Route]:
        sup = self.supervisor

        async def body(request: Request) -> dict:
            try:
                value = await request.json()
            except ValueError:
                return {}
            return value if isinstance(value, dict) else {}

        async def runs_list(request: Request) -> JSONResponse:
            return JSONResponse(await run_in_threadpool(sup.runs))

        async def create(request: Request) -> JSONResponse:
            data = await body(request)
            name = data.get("name") or time.strftime("run-%m%d-%H%M%S")
            info = await run_in_threadpool(sup.create, name, data.get("values"), data.get("preset"))
            if data.get("start"):
                info = await run_in_threadpool(sup.start, name)
            return JSONResponse(info)

        async def backups(request: Request) -> JSONResponse:
            return JSONResponse(await run_in_threadpool(sup.backups, request.path_params["name"]))

        async def one(request: Request) -> JSONResponse:
            name = request.path_params["name"]
            if request.method == "DELETE":
                return JSONResponse(await run_in_threadpool(sup.delete, name))
            return JSONResponse(await run_in_threadpool(sup.info, name))

        async def action(request: Request) -> JSONResponse:
            name, verb = request.path_params["name"], request.path_params["action"]
            if verb == "params":
                fn = sup.restart if request.query_params.get("restart") else sup.configure
                return JSONResponse(await run_in_threadpool(fn, name, await body(request)))
            if verb == "backup":
                return JSONResponse(await run_in_threadpool(sup.backup, name))
            if verb == "branch":
                data = await body(request)
                return JSONResponse(await run_in_threadpool(sup.branch, str(data.get("name", "")), name, data.get("values"),
                                                            bool(data.get("restart"))))
            if verb == "restore":
                return JSONResponse(await run_in_threadpool(sup.restore, name, str((await body(request)).get("backup", ""))))
            if verb == "watchdog":
                if sup.watchdog is None:
                    raise Refused("this application runs no watchdog", 404)
                return JSONResponse(sup.watchdog.set(name, bool((await body(request)).get("on", True))))
            if verb == "start":
                return JSONResponse(await run_in_threadpool(sup.start, name, None, await body(request)))
            fn = dict(stop=sup.stop, kill=sup.kill, save=sup.save, cancel=sup.cancel).get(verb)
            if fn is None:
                raise Refused(f"unknown action {verb!r}", 404)
            return JSONResponse(await run_in_threadpool(fn, name))

        async def job(request: Request) -> JSONResponse:
            p = request.path_params
            return JSONResponse(await run_in_threadpool(sup.job, p["name"], p["job"], p["verb"], await body(request)))

        return [Route("/api/runs", runs_list, methods=["GET"]), Route("/api/runs", create, methods=["POST"]),
                Route("/api/runs/{name}/jobs/{job}/{verb}", job, methods=["POST"]),
                Route("/api/runs/{name}", one, methods=["GET", "DELETE"]),
                Route("/api/runs/{name}/backups", backups, methods=["GET"]),
                Route("/api/runs/{name}/{action}", action, methods=["POST"])]

    async def live(self, ws: WebSocket) -> None:
        subs: dict[str, Topic] = {}
        try:
            async with Channel(ws) as channel:
                async for message in channel.messages(TICK):
                    if message is not None:
                        await self._subscribe(channel, subs, message)
                    now = time.monotonic()
                    for topic in list(subs.values()):
                        if now < topic.due:
                            continue
                        topic.due = now + topic.interval
                        try:
                            text = topic.poll()
                            if inspect.isawaitable(text):
                                text = await text
                        except Exception as error:
                            text = dumps(dict(topic=topic.id, kind="error", error=str(error)))
                            topic.due = now + 2.0
                        if text is not None:
                            await channel.send(text)
        finally:
            for topic in subs.values():
                topic.close()

    async def _subscribe(self, channel: Channel, subs: dict[str, Topic], message: dict) -> None:
        id = str(message.get("id", ""))
        if message.get("unsub"):
            old = subs.pop(id, None)
            if old is not None:
                old.close()
            return
        factory = self.topics.get(message.get("sub", ""))
        try:
            if factory is None:
                raise Refused(f"unknown topic {message.get('sub')!r}", 404)
            if id in subs:
                subs.pop(id).close()
            subs[id] = factory(message)
        except (Refused, KeyError, ValueError, TypeError) as error:
            await channel.send(dict(topic=id, kind="error", error=str(error)))


SAFE = {"GET", "HEAD", "OPTIONS"}


def _hostname(value: str) -> str:
    value = value.strip().lower()
    if value.startswith("["):
        return value[1:value.find("]")] if "]" in value else value
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def _allowed_host(name: str) -> bool:
    import ipaddress

    if not name or name in ("localhost", "testserver") or name.endswith((".local", ".localhost")):
        return True
    with contextlib.suppress(ValueError):
        ipaddress.ip_address(name)
        return True
    me = socket.gethostname().lower()
    extra = {h.strip().lower() for h in os.environ.get("KIT_HOSTS", "").split(",") if h.strip()}
    return name in extra or name == me or name == f"{me}.local"


class Guard:
    """Refuse unknown Host names (DNS rebinding) and cross-site actions or sockets (Origin host differs from Host)."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        host = _hostname(headers.get("host", ""))
        reason = None
        if not _allowed_host(host):
            reason = f"unknown host {host!r}; add it to KIT_HOSTS"
        elif scope["type"] == "websocket" or scope.get("method") not in SAFE:
            origin = headers.get("origin")
            if origin and origin != "null":
                from urllib.parse import urlsplit

                if (urlsplit(origin).hostname or "").lower() != host:
                    reason = "cross-site request refused"
            elif origin == "null":
                reason = "cross-site request refused"
        if reason is None:
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await receive()
            return await send({"type": "websocket.close", "code": 1008, "reason": reason})
        await JSONResponse(dict(error=reason), 403)(scope, receive, send)


class Revalidate:
    """Make browsers revalidate responses without their own cache policy, so that updates appear without a hard reload."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def wrapped(message) -> None:
            if message["type"] == "http.response.start":
                headers = message.setdefault("headers", [])
                if not any(k.lower() == b"cache-control" for k, _ in headers):
                    headers.append((b"cache-control", b"no-cache"))
            await send(message)

        await self.app(scope, receive, wrapped)


IMMUTABLE = "public, max-age=31536000, immutable"


def immutable(body: bytes, media_type: str, headers: dict | None = None) -> Response:
    """Return a response that browsers may cache forever, for content addressed by its key."""
    return Response(body, media_type=media_type, headers={"Cache-Control": IMMUTABLE, **(headers or {})})


class Files(StaticFiles):
    """Static files from a folder that may not exist yet, optionally cached forever."""

    def __init__(self, directory: Path, immutable: bool = False):
        super().__init__(directory=directory, check_dir=False)
        self.forever = immutable

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not Path(self.directory).is_dir():
            return await Response("Not found", 404)(scope, receive, send)
        await super().__call__(scope, receive, send)

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        if self.forever and response.status_code == 200:
            response.headers["Cache-Control"] = IMMUTABLE
        return response


class Embedded:
    """A uvicorn server running inside an existing event loop without taking over its signals."""

    def __init__(self, app, host: str = "127.0.0.1", port: int = 0):
        import uvicorn

        class Quiet(uvicorn.Server):
            @contextlib.contextmanager
            def capture_signals(self):
                yield

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port))
        self.sock.listen(128)
        self.port = self.sock.getsockname()[1]
        self.server = Quiet(uvicorn.Config(app, log_level="warning", ws="websockets-sansio", lifespan="off"))
        self.task: asyncio.Task | None = None

    async def start(self) -> None:
        self.task = asyncio.create_task(self.server.serve(sockets=[self.sock]))
        while not self.server.started and not self.task.done():
            await asyncio.sleep(0.01)

    async def close(self) -> None:
        self.server.should_exit = True
        if self.task is not None:
            await self.task
        self.sock.close()


def serve(app, host: str = "127.0.0.1", port: int = 8000, name: str = "", tls: tuple[str, str] | None = None) -> None:
    """Run an application with uvicorn, over HTTPS with a certificate and key, and print its address."""
    import uvicorn

    keys = dict(ssl_certfile=tls[0], ssl_keyfile=tls[1]) if tls else {}
    print(f"{name or 'Server'} on {'https' if tls else 'http'}://{host}:{port}", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning", ws="websockets-sansio", lifespan="off", **keys)
