"""Chrome DevTools Protocol (CDP) bridge over ADB for mobile WebXR/ARCore debugging."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass, field
import json
import sys
import time
from typing import Any, Callable, Optional
import urllib.error
import urllib.request

import httpx
import websockets

from adb_tools.adb_manager import AdbError, AdbManager, NoDeviceError

DEFAULT_CDP_PORT = 9222
CHROME_DEVTOOLS_SOCKET = "localabstract:chrome_devtools_remote"


@dataclass(slots=True)
class CdpTarget:
    """Debuggable Chrome page/worker target returned by `/json`."""

    id: str
    title: str
    url: str
    type: str
    websocket_debugger_url: Optional[str] = None
    devtools_frontend_url: Optional[str] = None


@dataclass(slots=True)
class CdpEvent:
    """Normalized CDP console/exception/log/page event."""

    timestamp: float
    kind: str  # console | exception | log | page
    level: str
    text: str
    source: Optional[str] = None
    url: Optional[str] = None
    line: Optional[int] = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class WebXrProbeResult:
    """WebXR & camera permission diagnostics evaluated inside the mobile Chrome tab."""

    url: Optional[str] = None
    is_secure_context: Optional[bool] = None
    has_navigator_xr: bool = False
    immersive_ar_supported: Optional[bool] = None
    camera_permission: Optional[str] = None
    user_agent: Optional[str] = None
    error: Optional[str] = None


@dataclass(slots=True)
class CdpDiagnostics:
    """Graceful status report when inspecting ADB + Chrome DevTools availability."""

    ok: bool
    adb_available: bool
    device_attached: bool
    device_serial: Optional[str] = None
    forward_active: bool = False
    devtools_reachable: bool = False
    browser_version: Optional[str] = None
    targets: list[CdpTarget] = field(default_factory=list)
    message: str = ""


class CdpError(RuntimeError):
    """Raised on explicit CDP RPC failure when connected."""


def _extract_remote_object_text(arg: dict[str, Any]) -> str:
    if "value" in arg:
        return str(arg["value"])
    if "description" in arg:
        return str(arg["description"])
    if "unserializableValue" in arg:
        return str(arg["unserializableValue"])
    return str(arg.get("type", "unknown"))


class CdpDebugger:
    """ADB-forwarded Chrome DevTools client for console streaming, JS eval, and WebXR checks."""

    def __init__(
        self,
        *,
        port: int = DEFAULT_CDP_PORT,
        serial: Optional[str] = None,
        adb_path: Optional[str] = None,
        adb_manager: Optional[AdbManager] = None,
    ) -> None:
        self.port = port
        self.serial = serial
        self._adb_path = adb_path
        self._adb = adb_manager
        self._ws: Any = None
        self._msg_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._events: list[CdpEvent] = []
        self._rx_task: Optional[asyncio.Task[None]] = None
        self._on_event: Optional[Callable[[CdpEvent], None]] = None

    def _get_adb(self) -> AdbManager:
        if self._adb is None:
            self._adb = AdbManager(adb_path=self._adb_path, serial=self.serial)
        return self._adb

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def forward_socket(self) -> str:
        """Forward `tcp:<port>` -> `localabstract:chrome_devtools_remote`."""
        adb = self._get_adb()
        return adb.setup_forward(self.port, CHROME_DEVTOOLS_SOCKET, serial=self.serial)

    async def fetch_version(self, timeout_s: float = 3.0) -> Optional[dict[str, Any]]:
        """Query Chrome `/json/version` over the forwarded port."""
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.get(f"{self.base_url}/json/version")
                if resp.status_code == 200:
                    return resp.json()
        except Exception:
            return None
        return None

    async def list_targets(self, timeout_s: float = 3.0) -> list[CdpTarget]:
        """Query Chrome `/json` (or `/json/list`) and parse page/worker targets."""
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.get(f"{self.base_url}/json")
                resp.raise_for_status()
                items = resp.json()
        except (httpx.HTTPError, ValueError):
            try:
                with urllib.request.urlopen(f"{self.base_url}/json", timeout=timeout_s) as r:
                    items = json.loads(r.read().decode("utf-8"))
            except (urllib.error.URLError, ValueError, OSError):
                return []

        targets: list[CdpTarget] = []
        for item in items if isinstance(items, list) else []:
            targets.append(
                CdpTarget(
                    id=str(item.get("id", "")),
                    title=str(item.get("title", "")),
                    url=str(item.get("url", "")),
                    type=str(item.get("type", "")),
                    websocket_debugger_url=item.get("webSocketDebuggerUrl"),
                    devtools_frontend_url=item.get("devtoolsFrontendUrl"),
                )
            )
        return targets

    async def diagnose(self) -> CdpDiagnostics:
        """Non-crashing diagnostic check covering ADB binary, device presence, and CDP HTTP."""
        try:
            adb = self._get_adb()
        except AdbError as exc:
            return CdpDiagnostics(
                ok=False,
                adb_available=False,
                device_attached=False,
                message=str(exc),
            )

        try:
            dev = adb.select_device(self.serial)
        except NoDeviceError as exc:
            return CdpDiagnostics(
                ok=False,
                adb_available=True,
                device_attached=False,
                message=(
                    f"{exc} Attach an Android phone via USB (with USB debugging enabled) "
                    "or connect via Wireless ADB."
                ),
            )
        except AdbError as exc:
            return CdpDiagnostics(
                ok=False,
                adb_available=True,
                device_attached=False,
                message=str(exc),
            )

        try:
            adb.setup_forward(self.port, CHROME_DEVTOOLS_SOCKET, serial=dev.serial)
        except AdbError as exc:
            return CdpDiagnostics(
                ok=False,
                adb_available=True,
                device_attached=True,
                device_serial=dev.serial,
                forward_active=False,
                message=f"Failed to forward DevTools socket on {dev.serial}: {exc}",
            )

        version = await self.fetch_version()
        targets = await self.list_targets()
        if version is None and not targets:
            return CdpDiagnostics(
                ok=False,
                adb_available=True,
                device_attached=True,
                device_serial=dev.serial,
                forward_active=True,
                devtools_reachable=False,
                message=(
                    f"Device {dev.serial} attached and port {self.port} forwarded, "
                    "but Chrome DevTools socket is unreachable. Open Chrome on the phone."
                ),
            )

        browser_str = version.get("Browser") if isinstance(version, dict) else None
        return CdpDiagnostics(
            ok=True,
            adb_available=True,
            device_attached=True,
            device_serial=dev.serial,
            forward_active=True,
            devtools_reachable=True,
            browser_version=browser_str,
            targets=targets,
            message=f"CDP ready on {dev.serial} ({len(targets)} target(s))",
        )

    def pick_target(
        self,
        targets: list[CdpTarget],
        *,
        url_contains: Optional[str] = None,
    ) -> Optional[CdpTarget]:
        """Select the best matching page target with a WebSocket debugger URL."""
        pages = [t for t in targets if t.type == "page" and t.websocket_debugger_url]
        if url_contains:
            for t in pages:
                if url_contains in t.url or url_contains in t.title:
                    return t
        for t in pages:
            if "/arcore" in t.url or "localhost:8443" in t.url or "localhost:8444" in t.url:
                return t
        if pages:
            return pages[0]
        with_ws = [t for t in targets if t.websocket_debugger_url]
        return with_ws[0] if with_ws else None

    async def connect(
        self,
        *,
        url_contains: Optional[str] = None,
        on_event: Optional[Callable[[CdpEvent], None]] = None,
    ) -> CdpTarget:
        """Forward socket, discover target, connect WebSocket, and enable CDP domains."""
        diag = await self.diagnose()
        if not diag.ok:
            raise CdpError(diag.message)

        target = self.pick_target(diag.targets, url_contains=url_contains)
        if target is None or not target.websocket_debugger_url:
            raise CdpError("No debuggable Chrome page target found on `/json`.")

        self._on_event = on_event
        self._ws = await websockets.connect(
            target.websocket_debugger_url,
            open_timeout=5.0,
            max_size=8 * 1024 * 1024,
        )
        self._rx_task = asyncio.create_task(self._recv_loop())

        for domain in ("Runtime", "Console", "Log", "Page"):
            await self.send_command(f"{domain}.enable")
        return target

    async def close(self) -> None:
        """Close the CDP WebSocket and cancel receiver task cleanly."""
        if self._rx_task is not None:
            self._rx_task.cancel()
            try:
                await self._rx_task
            except asyncio.CancelledError:
                pass
            self._rx_task = None

        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

        for fut in self._pending.values():
            if not fut.done():
                fut.cancel()
        self._pending.clear()

    async def __aenter__(self) -> "CdpDebugger":
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    async def send_command(
        self,
        method: str,
        params: Optional[dict[str, Any]] = None,
        *,
        timeout_s: float = 8.0,
    ) -> dict[str, Any]:
        """Send a CDP JSON-RPC command and await its response."""
        if self._ws is None:
            raise CdpError("CDP WebSocket is not connected.")

        self._msg_id += 1
        cmd_id = self._msg_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[cmd_id] = fut

        payload: dict[str, Any] = {"id": cmd_id, "method": method}
        if params:
            payload["params"] = params

        await self._ws.send(json.dumps(payload))
        try:
            resp = await asyncio.wait_for(fut, timeout=timeout_s)
        finally:
            self._pending.pop(cmd_id, None)

        if "error" in resp:
            err = resp["error"]
            raise CdpError(f"CDP {method} error {err.get('code')}: {err.get('message')}")
        return resp.get("result", {})

    async def evaluate(
        self,
        expression: str,
        *,
        await_promise: bool = True,
        return_by_value: bool = True,
        timeout_s: float = 8.0,
    ) -> Any:
        """Evaluate JavaScript in the connected Chrome tab via `Runtime.evaluate`."""
        result = await self.send_command(
            "Runtime.evaluate",
            {
                "expression": expression,
                "awaitPromise": await_promise,
                "returnByValue": return_by_value,
                "userGesture": False,
            },
            timeout_s=timeout_s,
        )
        if "exceptionDetails" in result:
            details = result["exceptionDetails"]
            exc_text = details.get("text") or "Uncaught JS exception"
            exc_obj = details.get("exception", {})
            desc = exc_obj.get("description") or exc_text
            raise CdpError(f"JS evaluation exception: {desc}")

        remote = result.get("result", {})
        if return_by_value and "value" in remote:
            return remote["value"]
        return remote

    async def check_webxr_status(self) -> WebXrProbeResult:
        """Inspect WebXR `immersive-ar` support and camera permissions in the active tab."""
        probe_js = """
        (async () => {
            const out = {
                url: location.href,
                is_secure_context: Boolean(window.isSecureContext),
                has_navigator_xr: Boolean(navigator.xr),
                immersive_ar_supported: null,
                camera_permission: null,
                user_agent: navigator.userAgent || null,
                error: null
            };
            try {
                if (navigator.xr && typeof navigator.xr.isSessionSupported === 'function') {
                    out.immersive_ar_supported = await navigator.xr.isSessionSupported('immersive-ar');
                }
            } catch (e) {
                out.error = String(e);
            }
            try {
                if (navigator.permissions && typeof navigator.permissions.query === 'function') {
                    const st = await navigator.permissions.query({ name: 'camera' });
                    out.camera_permission = st.state;
                }
            } catch (e) {
                if (!out.error) out.error = String(e);
            }
            return out;
        })()
        """
        data = await self.evaluate(probe_js, await_promise=True, return_by_value=True)
        if not isinstance(data, dict):
            return WebXrProbeResult(error=f"Unexpected probe result: {data!r}")
        return WebXrProbeResult(
            url=data.get("url"),
            is_secure_context=data.get("is_secure_context"),
            has_navigator_xr=bool(data.get("has_navigator_xr", False)),
            immersive_ar_supported=data.get("immersive_ar_supported"),
            camera_permission=data.get("camera_permission"),
            user_agent=data.get("user_agent"),
            error=data.get("error"),
        )

    async def collect_events(self, duration_s: float = 3.0) -> list[CdpEvent]:
        """Collect console/exception/log/page events for `duration_s` seconds."""
        start_len = len(self._events)
        await asyncio.sleep(max(0.0, duration_s))
        return list(self._events[start_len:])

    @property
    def events(self) -> list[CdpEvent]:
        return list(self._events)

    async def _recv_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                msg = json.loads(raw)
                if "id" in msg:
                    fut = self._pending.get(int(msg["id"]))
                    if fut and not fut.done():
                        fut.set_result(msg)
                    continue

                method = msg.get("method")
                params = msg.get("params", {})
                if not method:
                    continue
                ev = self._parse_event(method, params)
                if ev is not None:
                    self._events.append(ev)
                    if len(self._events) > 2000:
                        self._events = self._events[-1000:]
                    if self._on_event is not None:
                        self._on_event(ev)
        except asyncio.CancelledError:
            raise
        except Exception:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(CdpError("CDP WebSocket disconnected"))

    def _parse_event(self, method: str, params: dict[str, Any]) -> Optional[CdpEvent]:
        now = time.time()
        if method == "Runtime.consoleAPICalled":
            args = params.get("args", [])
            text = " ".join(_extract_remote_object_text(a) for a in args)
            return CdpEvent(
                timestamp=now,
                kind="console",
                level=str(params.get("type", "log")),
                text=text,
                source="Runtime.consoleAPICalled",
                raw=params,
            )

        if method == "Runtime.exceptionThrown":
            details = params.get("exceptionDetails", {})
            exc = details.get("exception", {})
            text = exc.get("description") or details.get("text") or "Uncaught JS exception"
            return CdpEvent(
                timestamp=now,
                kind="exception",
                level="error",
                text=str(text),
                source="Runtime.exceptionThrown",
                url=details.get("url"),
                line=details.get("lineNumber"),
                raw=params,
            )

        if method == "Console.messageAdded":
            m = params.get("message", {})
            return CdpEvent(
                timestamp=now,
                kind="console",
                level=str(m.get("level", "log")),
                text=str(m.get("text", "")),
                source=str(m.get("source", "console")),
                url=m.get("url"),
                line=m.get("line"),
                raw=params,
            )

        if method == "Log.entryAdded":
            entry = params.get("entry", {})
            return CdpEvent(
                timestamp=now,
                kind="log",
                level=str(entry.get("level", "info")),
                text=str(entry.get("text", "")),
                source=str(entry.get("source", "browser")),
                url=entry.get("url"),
                line=entry.get("lineNumber"),
                raw=params,
            )

        if method.startswith("Page."):
            return CdpEvent(
                timestamp=now,
                kind="page",
                level="info",
                text=f"{method} {json.dumps(params)}" if params else method,
                source=method,
                url=params.get("frame", {}).get("url") if isinstance(params.get("frame"), dict) else None,
                raw=params,
            )

        return None


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m adb_tools.cdp_debugger",
        description="Chrome DevTools Protocol inspector for mobile ARCore WebXR pages.",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_CDP_PORT, help="Local CDP forward port")
    parser.add_argument("--serial", default=None, help="Target ADB device serial")
    parser.add_argument("--adb-path", default=None, help="Explicit path to adb.exe / adb")
    parser.add_argument("--url-filter", default=None, help="Substring to match Chrome tab URL/title")
    parser.add_argument("--eval", dest="eval_js", default=None, help="Run Runtime.evaluate expression")
    parser.add_argument("--check-webxr", action="store_true", help="Probe WebXR & camera permission")
    parser.add_argument(
        "--stream",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="Stream console/log/exception events for N seconds (0 = skip streaming)",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    return parser


async def _run_cli(args: argparse.Namespace) -> int:
    dbg = CdpDebugger(port=args.port, serial=args.serial, adb_path=args.adb_path)
    diag = await dbg.diagnose()

    if not diag.ok:
        payload = asdict(diag)
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"[cdp_debugger] {diag.message}", file=sys.stderr)
        return 1

    if not args.eval_js and not args.check_webxr and args.stream <= 0.0:
        payload = asdict(diag)
        print(json.dumps(payload, indent=2))
        return 0

    def _printer(ev: CdpEvent) -> None:
        if not args.json:
            print(f"[{ev.kind}:{ev.level}] {ev.text}")

    try:
        async with dbg:
            target = await dbg.connect(url_contains=args.url_filter, on_event=_printer)
            result: dict[str, Any] = {
                "target": asdict(target),
            }
            if args.check_webxr:
                result["webxr"] = asdict(await dbg.check_webxr_status())
            if args.eval_js:
                result["eval"] = await dbg.evaluate(args.eval_js)
            if args.stream > 0.0:
                events = await dbg.collect_events(args.stream)
                result["events"] = [asdict(e) for e in events]

            if args.json or not args.stream:
                print(json.dumps(result, indent=2, default=str))
        return 0
    except CdpError as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
        else:
            print(f"[cdp_debugger] {exc}", file=sys.stderr)
        return 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
