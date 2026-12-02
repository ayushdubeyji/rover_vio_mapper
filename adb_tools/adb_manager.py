"""ADB device discovery, reverse tunneling, wireless ADB, stay-awake, and Chrome launcher."""

from __future__ import annotations

import argparse
import atexit
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Iterable, Literal, Optional

ARCORE_PACKAGE = "com.google.ar.core"
CHROME_COMPONENT = "com.android.chrome/com.google.android.apps.chrome.Main"
DEFAULT_ARCORE_URL = "http://localhost:8443/arcore"
_IPV4_RE = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b")


class AdbError(RuntimeError):
    """Base error for ADB tooling failures."""


class AdbNotFoundError(AdbError):
    """Raised when adb executable cannot be located."""


class NoDeviceError(AdbError):
    """Raised when no matching Android device is attached/online."""


class AdbCommandError(AdbError):
    """Raised when an adb invocation returns a non-zero exit code."""

    def __init__(self, cmd: list[str], returncode: int, stdout: str, stderr: str) -> None:
        self.cmd = cmd
        self.returncode = returncode
        self.stdout = stdout.strip()
        self.stderr = stderr.strip()
        detail = self.stderr or self.stdout or f"exit code {returncode}"
        super().__init__(f"ADB command failed ({returncode}): {' '.join(cmd)} -> {detail}")


@dataclass(slots=True)
class AdbDevice:
    """Attached Android device parsed from `adb devices -l`."""

    serial: str
    state: str
    transport: Literal["usb", "tcp", "unknown"]
    model: Optional[str] = None
    product: Optional[str] = None
    device: Optional[str] = None
    transport_id: Optional[str] = None
    aliases: list[str] = field(default_factory=list)

    @property
    def is_online(self) -> bool:
        return self.state == "device"

    @property
    def is_tls_mdns(self) -> bool:
        return "._adb-tls-connect._tcp" in self.serial or "._tcp" in self.serial

    @property
    def is_ip_port(self) -> bool:
        return ":" in self.serial and not self.is_tls_mdns


@dataclass(slots=True)
class ArCoreStatus:
    """Result of checking Google Play Services for AR (`com.google.ar.core`)."""

    installed: bool
    package: str = ARCORE_PACKAGE
    package_path: Optional[str] = None
    version_name: Optional[str] = None
    version_code: Optional[str] = None
    error: Optional[str] = None


@dataclass(slots=True)
class WirelessAdbResult:
    """Outcome of USB -> TCP/IP wireless ADB transition and reverse tunnel setup."""

    usb_serial: str
    ip: str
    port: int
    tcp_serial: str
    connected: bool
    reverse_applied: bool
    message: str


def locate_adb(explicit_path: Optional[str] = None) -> str:
    """Locate adb.exe / adb across PATH and common Windows/POSIX Android SDK locations."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())

    env_adb = os.environ.get("ADB_PATH")
    if env_adb:
        candidates.append(Path(env_adb).expanduser())

    for exe_name in ("adb", "adb.exe"):
        found = shutil.which(exe_name)
        if found:
            candidates.append(Path(found))

    for env_var in ("ANDROID_HOME", "ANDROID_SDK_ROOT", "ANDROID_SDK_HOME"):
        sdk_root = os.environ.get(env_var)
        if sdk_root:
            candidates.append(Path(sdk_root) / "platform-tools" / "adb.exe")
            candidates.append(Path(sdk_root) / "platform-tools" / "adb")

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data) / "Android" / "Sdk" / "platform-tools" / "adb.exe")

    home = Path.home()
    candidates.extend(
        [
            Path(r"C:\Users\dell\AppData\Local\Android\Sdk\platform-tools\adb.exe"),
            home / "AppData" / "Local" / "Android" / "Sdk" / "platform-tools" / "adb.exe",
            Path(r"C:\Android\Sdk\platform-tools\adb.exe"),
            Path(r"C:\Program Files (x86)\Android\android-sdk\platform-tools\adb.exe"),
            Path(r"C:\platform-tools\adb.exe"),
            home / "Android" / "Sdk" / "platform-tools" / "adb",
            Path("/usr/bin/adb"),
            Path("/usr/local/bin/adb"),
        ]
    )

    seen: set[str] = set()
    for path in candidates:
        key = str(path).lower()
        if key in seen:
            continue
        seen.add(key)
        if path.is_file():
            return str(path)

    raise AdbNotFoundError(
        "Could not locate adb executable. Checked PATH and Android SDK platform-tools "
        "(e.g. C:\\Users\\dell\\AppData\\Local\\Android\\Sdk\\platform-tools\\adb.exe)."
    )


def _is_valid_ipv4(addr: str) -> bool:
    parts = addr.split(".")
    if len(parts) != 4:
        return False
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return False
    return all(0 <= n <= 255 for n in nums) and not addr.startswith("127.") and addr != "0.0.0.0"


class AdbManager:
    """High-level ADB helper with context-managed screen stay-awake cleanup."""

    def __init__(
        self,
        adb_path: Optional[str] = None,
        serial: Optional[str] = None,
        timeout_s: float = 12.0,
    ) -> None:
        self.adb_path = locate_adb(adb_path)
        self.serial = serial
        self.timeout_s = timeout_s
        self._stayon_serials: set[str] = set()
        self._atexit_registered = False

    def __enter__(self) -> "AdbManager":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        """Restore `svc power stayon false` on any device activated by this instance."""
        for serial in list(self._stayon_serials):
            try:
                self.set_stay_awake(False, serial=serial)
            except AdbError:
                self._stayon_serials.discard(serial)

    def _register_atexit(self) -> None:
        if not self._atexit_registered:
            atexit.register(self.cleanup)
            self._atexit_registered = True

    def run(
        self,
        args: Iterable[str],
        *,
        serial: Optional[str] = None,
        transport_id: Optional[str] = None,
        timeout_s: Optional[float] = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        """Run an ADB subcommand, targeting `-s <serial>` or `-t <transport_id>`."""
        cmd = [self.adb_path]
        target = serial if serial is not None else self.serial
        if transport_id and not target:
            cmd.extend(["-t", str(transport_id)])
        elif target:
            cmd.extend(["-s", target])
        cmd.extend(args)

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s or self.timeout_s,
            check=False,
        )
        if check and proc.returncode != 0:
            raise AdbCommandError(cmd, proc.returncode, proc.stdout, proc.stderr)
        return proc

    @staticmethod
    def _deduplicate_tcp_devices(devices: list[AdbDevice]) -> list[AdbDevice]:
        """Collapse duplicate `<ip>:<port>` and `._adb-tls-connect._tcp` handles for the same device."""
        ip_devs = [d for d in devices if d.is_online and d.is_ip_port]
        if not ip_devs:
            return devices

        def _fingerprint(d: AdbDevice) -> tuple[Optional[str], Optional[str], Optional[str]]:
            return (d.product, d.model, d.device)

        kept: list[AdbDevice] = []
        for dev in devices:
            if dev.is_online and dev.is_tls_mdns:
                fp = _fingerprint(dev)
                match = next(
                    (
                        ip_d
                        for ip_d in ip_devs
                        if (any(fp) and _fingerprint(ip_d) == fp) or (not any(fp) and len(ip_devs) == 1)
                    ),
                    None,
                )
                if match is not None:
                    match.aliases.append(dev.serial)
                    continue
            kept.append(dev)
        return kept

    def list_devices(
        self,
        *,
        only_online: bool = False,
        deduplicate: bool = True,
    ) -> list[AdbDevice]:
        """Return devices reported by `adb devices -l`, deduplicating TLS mDNS aliases."""
        proc = self.run(["devices", "-l"], serial="", check=True)
        devices: list[AdbDevice] = []
        for raw_line in proc.stdout.splitlines():
            line = raw_line.strip()
            if (
                not line
                or line.startswith("List of devices")
                or line.startswith("*")
            ):
                continue
            tokens = line.split()
            if len(tokens) < 2:
                continue
            dev_serial, state = tokens[0], tokens[1]
            meta: dict[str, str] = {}
            for tok in tokens[2:]:
                if ":" in tok:
                    k, v = tok.split(":", 1)
                    meta[k] = v

            if ":" in dev_serial or "._adb-tls-connect._tcp" in dev_serial or "._tcp" in dev_serial:
                transport: Literal["usb", "tcp", "unknown"] = "tcp"
            elif "usb" in meta or dev_serial:
                transport = "usb"
            else:
                transport = "unknown"

            dev = AdbDevice(
                serial=dev_serial,
                state=state,
                transport=transport,
                model=meta.get("model"),
                product=meta.get("product"),
                device=meta.get("device"),
                transport_id=meta.get("transport_id"),
            )
            if only_online and not dev.is_online:
                continue
            devices.append(dev)
        return self._deduplicate_tcp_devices(devices) if deduplicate else devices

    def select_device(
        self,
        serial: Optional[str] = None,
        *,
        prefer_usb: bool = False,
    ) -> AdbDevice:
        """Select a single online device or raise NoDeviceError with actionable diagnostics."""
        target = serial or self.serial
        raw_devices = self.list_devices(only_online=False, deduplicate=False)
        devices = self._deduplicate_tcp_devices(raw_devices)
        online = [d for d in devices if d.is_online]

        if target:
            for dev in raw_devices:
                if dev.is_online and dev.serial == target:
                    return dev
            offline = [d for d in raw_devices if d.serial == target]
            if offline:
                raise NoDeviceError(
                    f"Device {target} is in state '{offline[0].state}' (expected 'device')."
                )
            raise NoDeviceError(f"Device '{target}' not found in `adb devices -l`.")

        if not online:
            if devices:
                states = ", ".join(f"{d.serial}({d.state})" for d in devices)
                raise NoDeviceError(f"No online ADB devices (saw: {states}). Accept USB debugging prompt.")
            raise NoDeviceError("No Android devices detected over USB or TCP.")

        if prefer_usb:
            usb_devs = [d for d in online if d.transport == "usb"]
            if usb_devs:
                return usb_devs[0]

        if len(online) > 1:
            usb_devs = [d for d in online if d.transport == "usb"]
            if len(usb_devs) == 1:
                return usb_devs[0]
            ip_devs = [d for d in online if d.is_ip_port]
            if len(ip_devs) == 1 and all(d.transport == "tcp" for d in online):
                return ip_devs[0]
            serials = ", ".join(d.serial for d in online)
            raise NoDeviceError(
                f"Multiple online ADB devices found ({serials}); specify --serial explicitly."
            )
        return online[0]

    def check_arcore(self, serial: Optional[str] = None) -> ArCoreStatus:
        """Verify `com.google.ar.core` is installed via `pm path` and read its version."""
        dev = self.select_device(serial)
        proc = self.run(["shell", "pm", "path", ARCORE_PACKAGE], serial=dev.serial, check=False)
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("package:")]
        if proc.returncode != 0 or not lines:
            err = proc.stderr.strip() or "com.google.ar.core not installed on device"
            return ArCoreStatus(installed=False, error=err)

        pkg_path = lines[0].split("package:", 1)[1].strip()
        version_name: Optional[str] = None
        version_code: Optional[str] = None
        dump = self.run(
            ["shell", "dumpsys", "package", ARCORE_PACKAGE],
            serial=dev.serial,
            check=False,
        )
        if dump.returncode == 0:
            for ln in dump.stdout.splitlines():
                s = ln.strip()
                if version_name is None and s.startswith("versionName="):
                    version_name = s.split("=", 1)[1].strip()
                elif version_code is None and s.startswith("versionCode="):
                    version_code = s.split("=", 1)[1].split()[0].strip()
                if version_name and version_code:
                    break

        return ArCoreStatus(
            installed=True,
            package_path=pkg_path,
            version_name=version_name,
            version_code=version_code,
        )

    def setup_reverse(
        self,
        port: int = 8443,
        remote_port: Optional[int] = None,
        serial: Optional[str] = None,
    ) -> str:
        """Apply `adb reverse tcp:<port> tcp:<remote_port>` so phone localhost reaches PC."""
        dev = self.select_device(serial)
        target_port = remote_port if remote_port is not None else port
        self.run(["reverse", f"tcp:{port}", f"tcp:{target_port}"], serial=dev.serial, check=True)
        return f"tcp:{port} -> tcp:{target_port} ({dev.serial})"

    def remove_reverse(self, port: Optional[int] = 8443, serial: Optional[str] = None) -> None:
        """Remove a specific or all `adb reverse` tunnels."""
        dev = self.select_device(serial)
        args = ["reverse", "--remove", f"tcp:{port}"] if port is not None else ["reverse", "--remove-all"]
        self.run(args, serial=dev.serial, check=False)

    def list_reverse(self, serial: Optional[str] = None) -> list[str]:
        """List active reverse tunnels for the selected device."""
        dev = self.select_device(serial)
        proc = self.run(["reverse", "--list"], serial=dev.serial, check=True)
        return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]

    def setup_forward(
        self,
        local_port: int,
        remote_spec: str,
        serial: Optional[str] = None,
    ) -> str:
        """Apply `adb forward tcp:<local_port> <remote_spec>` (used by CDP debugger)."""
        dev = self.select_device(serial)
        self.run(["forward", f"tcp:{local_port}", remote_spec], serial=dev.serial, check=True)
        return f"tcp:{local_port} -> {remote_spec} ({dev.serial})"

    def get_wlan_ip(self, serial: Optional[str] = None) -> Optional[str]:
        """Discover the phone's Wi-Fi IPv4 address via `ip route` then `ip addr show wlan0`."""
        dev = self.select_device(serial)
        route_proc = self.run(["shell", "ip", "route"], serial=dev.serial, check=False)
        if route_proc.returncode == 0:
            for ln in route_proc.stdout.splitlines():
                if "wlan0" in ln and "src" in ln:
                    match = re.search(r"\bsrc\s+(\d{1,3}(?:\.\d{1,3}){3})\b", ln)
                    if match and _is_valid_ipv4(match.group(1)):
                        return match.group(1)

        addr_proc = self.run(["shell", "ip", "addr", "show", "wlan0"], serial=dev.serial, check=False)
        if addr_proc.returncode == 0:
            for ln in addr_proc.stdout.splitlines():
                if "inet " in ln:
                    match = _IPV4_RE.search(ln)
                    if match and _is_valid_ipv4(match.group(1)):
                        return match.group(1)
        return None

    def setup_wireless_adb(
        self,
        port: int = 5555,
        reverse_port: Optional[int] = 8443,
        usb_serial: Optional[str] = None,
        wait_s: float = 1.5,
        force_tcpip: bool = False,
    ) -> WirelessAdbResult:
        """Enable `adb tcpip` (unless already wireless TLS without `force_tcpip`) and re-apply `adb reverse`."""
        dev = self.select_device(usb_serial, prefer_usb=True)
        ip = self.get_wlan_ip(serial=dev.serial)
        if not ip:
            raise AdbError(
                f"Unable to read wlan0 IPv4 address from device {dev.serial}. "
                "Verify phone Wi-Fi is connected to the same LAN."
            )

        if dev.transport == "tcp" and not force_tcpip:
            active_serial = dev.serial
            active_port = port
            if dev.is_ip_port:
                try:
                    active_port = int(dev.serial.rsplit(":", 1)[1])
                except ValueError:
                    active_port = port
            self.serial = active_serial
            reverse_applied = False
            if reverse_port is not None:
                self.setup_reverse(port=reverse_port, serial=active_serial)
                reverse_applied = True
            return WirelessAdbResult(
                usb_serial=dev.serial,
                ip=ip,
                port=active_port,
                tcp_serial=active_serial,
                connected=True,
                reverse_applied=reverse_applied,
                message=f"Already connected via wireless ADB ({active_serial}); skipped tcpip",
            )

        if dev.transport == "usb" or force_tcpip:
            self.run(["tcpip", str(port)], serial=dev.serial, check=True)
            time.sleep(max(0.2, wait_s))

        tcp_serial = f"{ip}:{port}"
        conn = self.run(["connect", tcp_serial], serial="", check=False)
        conn_out = (conn.stdout + " " + conn.stderr).strip()

        connected = False
        for _ in range(5):
            online = [
                d
                for d in self.list_devices(only_online=True, deduplicate=False)
                if d.serial == tcp_serial
            ]
            if online:
                connected = True
                break
            time.sleep(0.4)

        if not connected:
            return WirelessAdbResult(
                usb_serial=dev.serial,
                ip=ip,
                port=port,
                tcp_serial=tcp_serial,
                connected=False,
                reverse_applied=False,
                message=conn_out or f"Failed to verify {tcp_serial} online",
            )

        self.serial = tcp_serial
        reverse_applied = False
        if reverse_port is not None:
            self.setup_reverse(port=reverse_port, serial=tcp_serial)
            reverse_applied = True

        return WirelessAdbResult(
            usb_serial=dev.serial,
            ip=ip,
            port=port,
            tcp_serial=tcp_serial,
            connected=True,
            reverse_applied=reverse_applied,
            message=conn_out or f"Connected to {tcp_serial}",
        )

    def set_stay_awake(
        self,
        enabled: bool = True,
        *,
        mode: Literal["true", "usb", "ac", "wireless"] = "true",
        serial: Optional[str] = None,
        strict: bool = False,
    ) -> bool:
        """Set `svc power stayon` on the device and track it for cleanup on exit.

        Returns True if `svc power stayon` succeeded, or False when an OEM ROM denies
        the shell command (e.g. exit code 137 / SecurityException) and `strict=False`.
        """
        dev = self.select_device(serial)
        val = mode if enabled else "false"
        proc = self.run(["shell", "svc", "power", "stayon", val], serial=dev.serial, check=False)
        if proc.returncode == 0:
            if enabled:
                self._stayon_serials.add(dev.serial)
                self._register_atexit()
            else:
                self._stayon_serials.discard(dev.serial)
            return True

        self._stayon_serials.discard(dev.serial)
        if strict:
            raise AdbCommandError(
                [self.adb_path, "-s", dev.serial, "shell", "svc", "power", "stayon", val],
                proc.returncode,
                proc.stdout,
                proc.stderr,
            )
        return False

    def launch_chrome(
        self,
        url: str = DEFAULT_ARCORE_URL,
        *,
        serial: Optional[str] = None,
        force_stop: bool = False,
    ) -> str:
        """Launch Android Chrome directly to the target WebXR/ARCore URL."""
        dev = self.select_device(serial)
        if force_stop:
            self.run(["shell", "am", "force-stop", "com.android.chrome"], serial=dev.serial, check=False)

        proc = self.run(
            [
                "shell",
                "am",
                "start",
                "-n",
                CHROME_COMPONENT,
                "-a",
                "android.intent.action.VIEW",
                "-d",
                url,
            ],
            serial=dev.serial,
            check=False,
        )
        if proc.returncode != 0:
            # Fallback to generic VIEW intent if Main activity alias differs on device.
            self.run(
                ["shell", "am", "start", "-a", "android.intent.action.VIEW", "-d", url],
                serial=dev.serial,
                check=True,
            )
        return f"Launched Chrome -> {url} on {dev.serial}"


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m adb_tools.adb_manager",
        description="Android ADB automation for rover_vio_mapper (ARCore WebXR bridge).",
    )
    parser.add_argument("--adb-path", default=None, help="Explicit path to adb.exe / adb")
    parser.add_argument("--serial", default=None, help="Target ADB device serial")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")

    sub = parser.add_subparsers(dest="command", required=True)

    p_dev = sub.add_parser("devices", help="List attached USB/TCP Android devices")
    p_dev.add_argument("--raw", action="store_true", help="Do not deduplicate TLS mDNS aliases")
    sub.add_parser("check-arcore", help="Check if com.google.ar.core is installed")

    p_rev = sub.add_parser("reverse", help="Configure adb reverse tcp:<port> tcp:<remote>")
    p_rev.add_argument("--port", type=int, default=8443)
    p_rev.add_argument("--remote-port", type=int, default=None)
    p_rev.add_argument("--remove", action="store_true")

    p_wl = sub.add_parser("wireless", help="Switch USB ADB device to wireless TCP/IP ADB")
    p_wl.add_argument("--adb-port", type=int, default=5555)
    p_wl.add_argument("--port", type=int, default=8443, help="Reverse tunnel port to re-apply")
    p_wl.add_argument("--no-reverse", action="store_true")
    p_wl.add_argument("--force-tcpip", action="store_true", help="Force `adb tcpip` even if already wireless")

    p_stay = sub.add_parser("stayon", help="Set adb shell svc power stayon true|false")
    p_stay.add_argument("state", choices=["on", "off"])
    p_stay.add_argument("--strict", action="store_true", help="Fail if OEM ROM denies svc power stayon")

    p_launch = sub.add_parser("launch", help="Launch Android Chrome to the ARCore page")
    p_launch.add_argument("--url", default=DEFAULT_ARCORE_URL)
    p_launch.add_argument("--force-stop", action="store_true")

    p_prep = sub.add_parser(
        "prepare",
        help="Verify ARCore, setup reverse (and optional wireless ADB), stayon, and launch Chrome",
    )
    p_prep.add_argument("--port", type=int, default=8443)
    p_prep.add_argument("--https-port", type=int, default=None)
    p_prep.add_argument("--url", default=DEFAULT_ARCORE_URL)
    p_prep.add_argument("--wireless", action="store_true")
    p_prep.add_argument("--adb-port", type=int, default=5555)
    p_prep.add_argument("--force-tcpip", action="store_true")
    p_prep.add_argument("--no-stayon", action="store_true")
    p_prep.add_argument("--no-launch", action="store_true")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)

    def emit(payload: object) -> None:
        if args.json:
            print(json.dumps(payload, indent=2))
        elif isinstance(payload, str):
            print(payload)
        else:
            print(json.dumps(payload, indent=2))

    try:
        mgr = AdbManager(adb_path=args.adb_path, serial=args.serial)

        if args.command == "devices":
            devs = [
                asdict(d) | {"online": d.is_online}
                for d in mgr.list_devices(deduplicate=not args.raw)
            ]
            emit({"adb_path": mgr.adb_path, "devices": devs})
            return 0

        if args.command == "check-arcore":
            st = mgr.check_arcore()
            emit(asdict(st))
            return 0 if st.installed else 2

        if args.command == "reverse":
            if args.remove:
                mgr.remove_reverse(port=args.port)
                emit({"removed_port": args.port})
            else:
                msg = mgr.setup_reverse(port=args.port, remote_port=args.remote_port)
                emit({"reverse": msg})
            return 0

        if args.command == "wireless":
            rev_port = None if args.no_reverse else args.port
            res = mgr.setup_wireless_adb(
                port=args.adb_port,
                reverse_port=rev_port,
                force_tcpip=args.force_tcpip,
            )
            emit(asdict(res))
            return 0 if res.connected else 2

        if args.command == "stayon":
            enabled = args.state == "on"
            applied = mgr.set_stay_awake(enabled, strict=args.strict)
            emit({"stayon": enabled, "applied": applied})
            return 0

        if args.command == "launch":
            msg = mgr.launch_chrome(url=args.url, force_stop=args.force_stop)
            emit({"launched": msg})
            return 0

        if args.command == "prepare":
            dev = mgr.select_device(prefer_usb=args.wireless)
            arcore = mgr.check_arcore(serial=dev.serial)
            if args.wireless:
                wl = mgr.setup_wireless_adb(
                    port=args.adb_port,
                    reverse_port=args.port,
                    usb_serial=dev.serial,
                    force_tcpip=args.force_tcpip,
                )
                active_serial = wl.tcp_serial if wl.connected else dev.serial
            else:
                wl = None
                active_serial = dev.serial
                mgr.setup_reverse(port=args.port, serial=active_serial)

            if args.https_port:
                mgr.setup_reverse(port=args.https_port, serial=active_serial)

            stayon_applied = False
            if not args.no_stayon:
                stayon_applied = mgr.set_stay_awake(True, serial=active_serial)

            launched = None
            if not args.no_launch:
                launched = mgr.launch_chrome(url=args.url, serial=active_serial)

            emit(
                {
                    "adb_path": mgr.adb_path,
                    "serial": active_serial,
                    "arcore": asdict(arcore),
                    "wireless": asdict(wl) if wl else None,
                    "reverse_ports": [p for p in (args.port, args.https_port) if p],
                    "stayon": stayon_applied,
                    "launched": launched,
                }
            )
            return 0

    except AdbError as exc:
        if args.json:
            print(json.dumps({"error": str(exc), "type": type(exc).__name__}), file=sys.stderr)
        else:
            print(f"[adb_manager] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
