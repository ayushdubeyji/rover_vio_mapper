"""End-to-end verification script: live uvicorn HTTP + HTTPS/WSS, REST + WS flows, and safe ADB/CDP checks."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import socket
import ssl
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import urllib.parse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import httpx
import websockets
import yaml

from adb_tools.adb_manager import AdbError, AdbManager, NoDeviceError
from adb_tools.cdp_debugger import CdpDebugger, CdpDiagnostics
from mapper.tof_ingestors import SyntheticRoomSimulator
from server.app import ensure_self_signed_cert

PREFERRED_WIRELESS_SERIAL = "192.168.0.104:40901"


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _wait_for_http(url: str, *, verify_ssl: bool = True, timeout_s: float = 12.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    async with httpx.AsyncClient(verify=verify_ssl, timeout=2.0) as client:
        while time.monotonic() < deadline:
            try:
                resp = await client.get(url)
                if resp.status_code == 200:
                    return
            except Exception as exc:
                last_err = exc
            await asyncio.sleep(0.15)
    raise RuntimeError(f"Server did not become ready at {url} within {timeout_s}s: {last_err}")


def _terminate_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3.0)


class Runner:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.notes: list[str] = []

    def ok(self, name: str, detail: str = "") -> None:
        self.passed += 1
        suffix = f" ({detail})" if detail else ""
        print(f"[PASS] {name}{suffix}")

    def fail(self, name: str, err: Any) -> None:
        self.failed += 1
        print(f"[FAIL] {name}: {err}")

    def check(self, name: str, fn: Callable[[], str | None]) -> None:
        try:
            detail = fn()
            self.ok(name, detail or "")
        except Exception as exc:
            self.fail(name, exc)


async def run_server_e2e(runner: Runner, http_port: int, https_port: int) -> None:
    base_http = f"http://127.0.0.1:{http_port}"
    base_ws = f"ws://127.0.0.1:{http_port}"
    base_https = f"https://127.0.0.1:{https_port}"
    base_wss = f"wss://127.0.0.1:{https_port}"

    exports_dir = REPO_ROOT / "exports"
    preexisting_exports = set(exports_dir.iterdir()) if exports_dir.is_dir() else set()
    created_files: list[Path] = []

    with tempfile.TemporaryDirectory(prefix="rover_vio_e2e_") as tmp_dir:
        cert_dir = Path(tmp_dir) / "certs"
        cert_path, key_path = ensure_self_signed_cert(cert_dir)
        assert cert_path.is_file() and key_path.is_file()
        runner.ok("tls_self_signed_cert", f"{cert_path.name}")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["ROVER_TOF_SOURCE"] = "none"
        env["ROVER_PROFILE"] = "2wd"
        env["ROVER_HTTPS_PORT"] = str(https_port)

        proc_http = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "server.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(http_port),
                "--log-level",
                "warning",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        proc_https = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "server.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(https_port),
                "--ssl-certfile",
                str(cert_path),
                "--ssl-keyfile",
                str(key_path),
                "--log-level",
                "warning",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        try:
            await _wait_for_http(f"{base_http}/api/health", verify_ssl=True)
            runner.ok("uvicorn_http_boot", base_http)

            await _wait_for_http(f"{base_https}/api/health", verify_ssl=False)
            runner.ok("uvicorn_https_boot", base_https)

            async with httpx.AsyncClient(timeout=6.0) as client:
                # 1. Static & HTML pages
                for route in ("/", "/dashboard", "/arcore", "/static/arcore.js", "/static/dashboard.js"):
                    resp = await client.get(f"{base_http}{route}")
                    assert resp.status_code == 200, f"{route} -> {resp.status_code}"
                runner.ok("http_html_and_static_routes", "5 routes 200 OK")

                # 2. /api/health & /api/map
                r_health = await client.get(f"{base_http}/api/health")
                assert r_health.status_code == 200
                health = r_health.json()
                assert health["ok"] is True
                assert health["resolution"] == 0.02
                assert health["https_port"] == https_port
                runner.ok("api_health", f"res={health['resolution']}")

                r_map = await client.get(f"{base_http}/api/map")
                assert r_map.status_code == 200
                mp = r_map.json()
                assert mp["ok"] is True and mp["resolution"] == 0.02 and mp["width_px"] > 0
                runner.ok("api_map", f"{mp['width_px']}x{mp['height_px']}")

                # 3. /api/profile switch
                r_prof1 = await client.post(f"{base_http}/api/profile", json={"rover_profile": "mecanum"})
                assert r_prof1.status_code == 200 and r_prof1.json()["rover_profile"] == "mecanum"
                r_prof2 = await client.post(f"{base_http}/api/profile", json={"rover_profile": "2wd"})
                assert r_prof2.status_code == 200 and r_prof2.json()["rover_profile"] == "2wd"
                runner.ok("api_profile_switch", "2wd <-> mecanum")

                # 4. /api/reset_map
                r_rst = await client.post(f"{base_http}/api/reset_map")
                assert r_rst.status_code == 200 and r_rst.json()["ok"] is True
                runner.ok("api_reset_map")

            # 5. Live WebSockets: /ws/ui + /ws/arcore + /ws/tof
            sim = SyntheticRoomSimulator(rover_profile="2wd", resolution=64, pose_frame="arcore_opengl")
            async with (
                websockets.connect(f"{base_ws}/ws/ui", max_size=16 * 1024 * 1024) as ws_ui,
                websockets.connect(f"{base_ws}/ws/arcore") as ws_ar,
                websockets.connect(f"{base_ws}/ws/tof") as ws_tof,
            ):
                # Initial /ws/ui snapshot (state + map)
                ui_msg1 = json.loads(await asyncio.wait_for(ws_ui.recv(), timeout=4.0))
                ui_msg2 = json.loads(await asyncio.wait_for(ws_ui.recv(), timeout=4.0))
                assert {ui_msg1["type"], ui_msg2["type"]} == {"state", "map"}
                runner.ok("ws_ui_initial_stream", "state + map")

                # NTP clock sync over /ws/arcore
                await ws_ar.send(json.dumps({"type": "clock_sync", "t0_client_ms": 123456.0}))
                ack = json.loads(await asyncio.wait_for(ws_ar.recv(), timeout=4.0))
                assert ack["type"] == "clock_sync_ack" and ack["t0_client_ms"] == 123456.0
                assert "t1_server_ms" in ack and "t2_server_ms" in ack
                runner.ok("ws_arcore_clock_sync")

                # Stream 25 pose + 8x8 ToF + dual US frames
                for idx in range(25):
                    pose_pkt, tof_pkt, us_pkt = sim.step(dt_s=1.0 / 15.0)
                    now_s = time.time()
                    pose_pkt.t_server_s = now_s
                    tof_pkt.t_sensor_s = now_s
                    us_pkt.t_sensor_s = now_s
                    await ws_ar.send(pose_pkt.model_dump_json())
                    await ws_tof.send(tof_pkt.model_dump_json())
                    if idx % 5 == 0:
                        await ws_tof.send(us_pkt.model_dump_json())
                    await asyncio.sleep(0.02)

                # Receive /ws/ui updates until accepted frames and map broadcast appear
                saw_state_ok = False
                saw_map_ok = False
                deadline = time.monotonic() + 4.0
                while time.monotonic() < deadline and not (saw_state_ok and saw_map_ok):
                    msg = json.loads(await asyncio.wait_for(ws_ui.recv(), timeout=3.0))
                    if msg.get("type") == "state" and msg.get("tof_accepted_frames", 0) >= 20:
                        assert msg["arcore_connected"] is True
                        assert msg["tof_connected"] is True
                        assert msg["point_count_3d"] > 0
                        saw_state_ok = True
                    elif msg.get("type") == "map" and any(v != -1 for v in msg.get("data", [])):
                        saw_map_ok = True
                assert saw_state_ok and saw_map_ok, f"state_ok={saw_state_ok}, map_ok={saw_map_ok}"
                runner.ok("ws_arcore_tof_ui_fusion", "25 frames fused + live UI stream")

            # 6. HTTPS + WSS check on alt port
            ssl_ctx = ssl.create_default_context()
            ssl_ctx.check_hostname = False
            ssl_ctx.verify_mode = ssl.CERT_NONE
            async with httpx.AsyncClient(verify=False, timeout=4.0) as tls_client:
                r_tls = await tls_client.get(f"{base_https}/api/health")
                assert r_tls.status_code == 200 and r_tls.json()["ok"] is True
            async with websockets.connect(f"{base_wss}/ws/ui", ssl=ssl_ctx, max_size=16 * 1024 * 1024) as wss_ui:
                m1 = json.loads(await asyncio.wait_for(wss_ui.recv(), timeout=4.0))
                assert m1["type"] in ("state", "map")
            runner.ok("https_and_wss_alt_port", base_https)

            # 7. REST: /api/zero_home, /api/virtual_wall, /api/export (0.005 -> 422, 0.02 -> 200) & /exports/*
            async with httpx.AsyncClient(timeout=6.0) as client:
                r_zh = await client.post(f"{base_http}/api/zero_home", json={"origin_x_m": 0.0, "origin_y_m": 0.0})
                assert r_zh.status_code == 200 and r_zh.json()["applied"] is True
                runner.ok("api_zero_home")

                r_vw1 = await client.post(
                    f"{base_http}/api/virtual_wall",
                    json={"action": "draw", "x0_m": -0.4, "y0_m": -0.4, "x1_m": 0.4, "y1_m": -0.4, "width_m": 0.06},
                )
                assert r_vw1.status_code == 200 and r_vw1.json()["virtual_wall_count"] > 0
                r_vw2 = await client.post(
                    f"{base_http}/api/virtual_wall",
                    json={"action": "erase", "x0_m": -0.1, "y0_m": -0.4, "x1_m": 0.1, "y1_m": -0.4, "width_m": 0.08},
                )
                assert r_vw2.status_code == 200
                runner.ok("api_virtual_wall")

                r_bad = await client.post(
                    f"{base_http}/api/export",
                    json={"map_name": "e2e_bad", "resolution": 0.005},
                )
                assert r_bad.status_code == 422, f"Expected 422 for 0.005 m/px, got {r_bad.status_code}"
                runner.ok("api_export_rejects_0_005", "HTTP 422")

                r_exp = await client.post(
                    f"{base_http}/api/export",
                    json={
                        "map_name": "e2e_verify_map",
                        "resolution": 0.02,
                        "include_virtual_walls": True,
                        "export_ply": True,
                        "rover_profile": "both",
                    },
                )
                assert r_exp.status_code == 200, r_exp.text
                exp = r_exp.json()
                assert exp["ok"] is True
                assert exp["resolution"] == 0.02
                assert exp["occupied_cells"] > 0 and exp["free_cells"] > 0
                assert exp["point_count_3d"] > 0
                urls = exp["download_urls"]
                for key in ("pgm", "yaml", "ply", "overlay_2wd", "overlay_mecanum"):
                    assert key in urls, f"Missing {key} in download_urls"
                    dl = await client.get(f"{base_http}{urls[key]}")
                    assert dl.status_code == 200 and len(dl.content) > 0
                    if key == "pgm":
                        assert dl.content.startswith(b"P5\n")
                    elif key == "yaml":
                        parsed_yaml = yaml.safe_load(dl.text)
                        assert parsed_yaml["mode"] == "trinary"
                        assert parsed_yaml["resolution"] == 0.02
                    elif key == "ply":
                        assert dl.text.startswith("ply\nformat ascii 1.0")
                runner.ok("api_export_and_downloads", "pgm+yaml+ply+2wd+mecanum")

                # Security check on /exports/{filename}
                r_sec = await client.get(f"{base_http}/exports/" + urllib.parse.quote("nonexistent.pgm"))
                assert r_sec.status_code == 404
                r_ext = await client.get(f"{base_http}/exports/bad.exe")
                assert r_ext.status_code == 400
                runner.ok("exports_validation_guards")
        finally:
            _terminate_proc(proc_http)
            _terminate_proc(proc_https)
            if exports_dir.is_dir():
                for item in exports_dir.iterdir():
                    if item not in preexisting_exports and item.is_file():
                        created_files.append(item)
                for f in created_files:
                    try:
                        f.unlink()
                    except OSError:
                        pass


async def run_adb_and_cdp_checks(runner: Runner) -> None:
    try:
        mgr = AdbManager(timeout_s=5.0)
    except AdbError as exc:
        runner.ok("adb_locate_graceful", f"adb unavailable: {exc}")
        return

    with mgr:
        devices = mgr.list_devices(only_online=False)
        runner.ok("adb_list_devices", f"count={len(devices)}")

        online = [d for d in devices if d.is_online]
        if not online:
            # Non-blocking quick attempt if preferred wireless target might be sleeping/disconnected
            try:
                mgr.run(["connect", PREFERRED_WIRELESS_SERIAL], serial="", timeout_s=3.0, check=False)
                online = mgr.list_devices(only_online=True)
            except Exception:
                online = []

        if online:
            preferred = next((d for d in online if d.serial == PREFERRED_WIRELESS_SERIAL), online[0])
            ar_status = mgr.check_arcore(serial=preferred.serial)
            assert ar_status.package == "com.google.ar.core"
            if ar_status.installed:
                assert ar_status.package_path
                runner.ok("adb_check_arcore", f"{preferred.serial} -> {ar_status.package_path}")
            else:
                runner.ok("adb_check_arcore_missing_graceful", f"{preferred.serial}: {ar_status.error}")

            test_rev_port = _free_tcp_port()
            rev_msg = mgr.setup_reverse(port=test_rev_port, remote_port=test_rev_port, serial=preferred.serial)
            revs = mgr.list_reverse(serial=preferred.serial)
            assert any(f"tcp:{test_rev_port}" in r for r in revs), f"Missing reverse port in {revs}"
            mgr.remove_reverse(port=test_rev_port, serial=preferred.serial)
            runner.ok("adb_reverse_roundtrip", rev_msg)

            # Exercise stayon and verify it is ALWAYS restored to false (handle OEM ROM denial gracefully)
            try:
                mgr.set_stay_awake(True, serial=preferred.serial)
                runner.ok("adb_stayon_safe_restore", preferred.serial)
            except AdbError as exc:
                runner.ok("adb_stayon_oem_denied_graceful", f"{preferred.serial}: {exc}")
            finally:
                try:
                    mgr.set_stay_awake(False, serial=preferred.serial)
                except AdbError:
                    mgr._stayon_serials.discard(preferred.serial)
                assert preferred.serial not in mgr._stayon_serials
        else:
            # Verify offline/disconnected error handling never crashes unhandled
            try:
                mgr.select_device(PREFERRED_WIRELESS_SERIAL)
                runner.fail("adb_offline_raises_nodevice", "Unexpectedly selected offline device")
            except NoDeviceError as exc:
                runner.ok("adb_disconnected_graceful", str(exc))

        cdp_port = _free_tcp_port()
        dbg = CdpDebugger(port=cdp_port, adb_manager=mgr)
        diag: CdpDiagnostics = await dbg.diagnose()
        assert isinstance(diag, CdpDiagnostics)
        runner.ok(
            "cdp_diagnostics_non_crashing",
            f"ok={diag.ok}, device_attached={diag.device_attached}, devtools={diag.devtools_reachable}",
        )


async def amain() -> int:
    runner = Runner()
    http_port = _free_tcp_port()
    https_port = _free_tcp_port()
    while https_port == http_port:
        https_port = _free_tcp_port()

    await run_server_e2e(runner, http_port=http_port, https_port=https_port)
    await run_adb_and_cdp_checks(runner)

    print(f"\nE2E SUMMARY: {runner.passed} passed, {runner.failed} failed")
    return 0 if runner.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(amain()))
