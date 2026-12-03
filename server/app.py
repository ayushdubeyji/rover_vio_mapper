"""FastAPI + Uvicorn Hub for Smartphone ARCore VIO + VL53L5CX 8x8 ToF & Dual Ultrasonic Mapping."""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from contextlib import asynccontextmanager
import datetime
import ipaddress
import json
import logging
import math
import os
from pathlib import Path
import socket
import time
from typing import Any, Literal, Optional

from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, ConfigDict
import uvicorn
import yaml

from contracts.schemas import (
    ClockSyncRequest,
    ClockSyncResponse,
    DashboardStatusFrame,
    DEFAULT_MAP_RESOLUTION_M,
    MapExportRequest,
    PhonePresetRequest,
    PosePacket,
    QuatXYZW,
    ToFPacket,
    UltrasonicPacket,
    Vec3,
    VirtualWallStroke,
    WebXRDepthFrame,
    ZeroHomeRequest,
)
from mapper.exporter import DEFAULT_CONFIG_PATH, DEFAULT_EXPORTS_DIR, MapExporter
from mapper.grid_engine import OccupancyGridEngine
from mapper.tof_ingestors import (
    ROVER2WD_UDP_TELEM_PORT,
    SensorPacket,
    SerialToFIngestor,
    SyntheticRoomSimulator,
    UdpToFIngestor,
    parse_json_sensor_packet,
    parse_udp_datagram,
)
from mapper.transforms import PoseTransformManager, Transform3D, euler_to_rotmat, quat_to_euler, rotmat_to_quat

logger = logging.getLogger("rover_vio_mapper.server")

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_CERT_DIR = Path.home() / ".cache" / "rover_vio_mapper"
ALLOWED_EXPORT_SUFFIXES = {".pgm", ".yaml", ".ply"}
CONNECTION_TIMEOUT_S = 2.0


class ProfileSwitchRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    rover_profile: Literal["2wd", "mecanum"]


class RateTracker:
    """Sliding-window event rate (Hz) tracker."""

    def __init__(self, window_s: float = 2.0) -> None:
        self.window_s = float(window_s)
        self._times: deque[float] = deque()
        self.last_rx_s: float = 0.0

    def tick(self, now_s: Optional[float] = None) -> None:
        t = float(now_s) if now_s is not None else time.monotonic()
        self.last_rx_s = t
        self._times.append(t)
        self._prune(t)

    def _prune(self, now_s: float) -> None:
        cutoff = now_s - self.window_s
        while self._times and self._times[0] < cutoff:
            self._times.popleft()

    def hz(self, now_s: Optional[float] = None) -> float:
        t = float(now_s) if now_s is not None else time.monotonic()
        self._prune(t)
        if not self._times:
            return 0.0
        if len(self._times) == 1:
            return 1.0 if (t - self._times[0]) <= 1.0 else 0.0
        span = max(0.25, t - self._times[0])
        return round((len(self._times) - 1) / span, 2)

    def is_recent(self, timeout_s: float = CONNECTION_TIMEOUT_S, now_s: Optional[float] = None) -> bool:
        t = float(now_s) if now_s is not None else time.monotonic()
        return self.last_rx_s > 0.0 and (t - self.last_rx_s) <= timeout_s

    def reset(self) -> None:
        self._times.clear()
        self.last_rx_s = 0.0


def _discover_local_ips() -> list[str]:
    ips = {"127.0.0.1"}
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, family=socket.AF_INET):
            addr = info[4][0]
            if addr:
                ips.add(addr)
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            local_ip = sock.getsockname()[0]
            if local_ip:
                ips.add(local_ip)
    except OSError:
        pass
    return sorted(ips)


def ensure_self_signed_cert(cert_dir: Path = DEFAULT_CERT_DIR) -> tuple[Path, Path]:
    """Generate or reuse a SAN self-signed TLS certificate for fallback HTTPS/WSS."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "server.crt"
    key_path = cert_dir / "server.key"

    if cert_path.is_file() and key_path.is_file():
        return cert_path, key_path

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, "rover-vio-mapper"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Rover VIO Mapper"),
        ]
    )

    san_entries: list[x509.GeneralName] = [x509.DNSName("localhost")]
    for ip_str in _discover_local_ips():
        try:
            san_entries.append(x509.IPAddress(ipaddress.ip_address(ip_str)))
        except ValueError:
            continue

    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_encipherment=True,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .sign(private_key, hashes.SHA256())
    )

    key_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    )
    cert_bytes = cert.public_bytes(serialization.Encoding.PEM)
    key_path.write_bytes(key_bytes)
    cert_path.write_bytes(cert_bytes)
    return cert_path, key_path


def _parse_tof_source(spec: str, default_udp_port: int = ROVER2WD_UDP_TELEM_PORT, default_baud: int = 921600) -> tuple[str, dict[str, Any]]:
    raw = (spec or "none").strip()
    if not raw or raw.lower() in ("none", "ws"):
        return raw.lower() or "none", {}
    lower = raw.lower()
    if lower == "sim":
        return "sim", {}
    if lower == "udp":
        return "udp", {"port": default_udp_port}
    if lower.startswith("udp:"):
        _, port_str = raw.split(":", 1)
        return "udp", {"port": int(port_str)}
    if lower == "serial":
        return "serial", {"port": "", "baudrate": default_baud}
    if lower.startswith("serial:"):
        rest = raw.split(":", 1)[1]
        if "@" in rest:
            port, baud_str = rest.rsplit("@", 1)
            return "serial", {"port": port, "baudrate": int(baud_str)}
        if ":" in rest:
            port, baud_str = rest.rsplit(":", 1)
            if baud_str.isdigit():
                return "serial", {"port": port, "baudrate": int(baud_str)}
        return "serial", {"port": rest, "baudrate": default_baud}
    return lower, {}


class MapperHub:
    """Shared state, sensor fusion, ToF ingestors, and UI broadcaster."""

    def __init__(
        self,
        rover_profile: Literal["2wd", "mecanum"] = "2wd",
        config_path: Path = DEFAULT_CONFIG_PATH,
        exports_dir: Path = DEFAULT_EXPORTS_DIR,
        tof_source: str = "none",
        https_port: Optional[int] = 8444,
    ) -> None:
        self.config_path = Path(config_path)
        self.exports_dir = Path(exports_dir)
        self.rover_profile: Literal["2wd", "mecanum"] = rover_profile
        self.tof_source = tof_source
        self.https_port: Optional[int] = https_port if (https_port and https_port > 0) else None

        self.pose_mgr = PoseTransformManager.from_yaml(self.config_path, rover_profile=rover_profile)
        self.grid = OccupancyGridEngine.from_yaml(self.config_path, rover_profile=rover_profile)
        self.exporter = MapExporter(exports_dir=self.exports_dir, config_path=self.config_path)

        self.lock = asyncio.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._start_count = 0

        self.arcore_clients: set[WebSocket] = set()
        self.tof_clients: set[WebSocket] = set()
        self.ui_clients: set[WebSocket] = set()

        self.arcore_rate = RateTracker()
        self.onboard_pose_rate = RateTracker()
        self.tof_rate = RateTracker()
        self.arcore_tracking_state: str = "disconnected"
        self.last_screen_angle_deg: Optional[int] = None
        self.latest_battery_pct: Optional[float] = None
        self.depth_supported: bool = False
        self.latest_depth_stats: Optional[dict[str, Any]] = None

        self._map_dirty_event = asyncio.Event()
        self._ui_task: Optional[asyncio.Task[None]] = None
        self._sim_task: Optional[asyncio.Task[None]] = None
        self._udp_ingestor: Optional[UdpToFIngestor] = None
        self._serial_ingestor: Optional[SerialToFIngestor] = None

    def _load_yaml_cfg(self) -> dict[str, Any]:
        with open(self.config_path, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}

    def set_rover_profile(self, profile: Literal["2wd", "mecanum"]) -> None:
        cfg = self._load_yaml_cfg()
        rover_cfg = cfg["rovers"][profile]
        self.rover_profile = profile

        self.pose_mgr.t_base_phone = Transform3D.from_dict(rover_cfg["t_base_phone"])
        self.pose_mgr.t_base_tof = Transform3D.from_dict(rover_cfg["t_base_tof"])
        self.pose_mgr.phone_mount_preset = str(rover_cfg["t_base_phone"].get("preset", "flat_screen_up"))

        us_cfg = rover_cfg.get("ultrasonics", {})
        front_cfg = us_cfg.get("front_0deg", {})
        rear_cfg = us_cfg.get("rear_180deg", {})
        self.grid.rover_profile = profile
        if front_cfg:
            self.grid.t_base_us_front = Transform3D.from_dict(front_cfg)
            self.grid.us_min_dist_m = float(front_cfg.get("min_dist_m", self.grid.us_min_dist_m))
            self.grid.us_max_dist_m = float(front_cfg.get("max_dist_m", self.grid.us_max_dist_m))
        if rear_cfg:
            self.grid.t_base_us_rear = Transform3D.from_dict(rear_cfg)

        if self._udp_ingestor is not None:
            self._udp_ingestor.rover_profile = profile
        if self._serial_ingestor is not None:
            self._serial_ingestor.rover_profile = profile

    def list_phone_mount_presets(self) -> dict[str, dict[str, Any]]:
        cfg = self._load_yaml_cfg()
        return dict(cfg.get("phone_mount_presets", {}) or {})

    def set_phone_mount_preset(self, preset_name: str) -> str:
        presets = self.list_phone_mount_presets()
        if preset_name not in presets:
            raise ValueError(f"Unknown phone_mount_preset '{preset_name}'; available={list(presets.keys())}")
        self.pose_mgr.set_phone_mount_preset(preset_name, presets[preset_name])
        return preset_name

    async def start(self) -> None:
        self._start_count += 1
        if self._start_count > 1:
            return
        self._loop = asyncio.get_running_loop()
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self._ui_task = asyncio.create_task(self._ui_broadcast_loop(), name="ui_broadcast_loop")

        kind, opts = _parse_tof_source(self.tof_source)
        if kind == "sim":
            self._sim_task = asyncio.create_task(self._sim_loop(), name="synthetic_room_sim")
        elif kind == "udp":
            port = int(opts.get("port", ROVER2WD_UDP_TELEM_PORT))
            self._udp_ingestor = UdpToFIngestor(
                host="0.0.0.0",
                port=port,
                rover_profile=self.rover_profile,
                on_packet=self._on_async_sensor_packet,
            )
            await self._udp_ingestor.start()
            logger.info("UDP ToF ingestor listening on 0.0.0.0:%d", port)
        elif kind == "serial":
            port = str(opts.get("port", "")).strip()
            baud = int(opts.get("baudrate", 921600))
            if port:
                self._serial_ingestor = SerialToFIngestor(
                    port=port,
                    baudrate=baud,
                    rover_profile=self.rover_profile,
                    on_packet=self._on_thread_sensor_packet,
                )
                self._serial_ingestor.start()
                logger.info("Serial ToF ingestor reading %s @ %d", port, baud)
            else:
                logger.warning("tof-source='serial' requested without a serial port; waiting for /ws/tof")

    async def stop(self) -> None:
        if self._start_count <= 0:
            return
        self._start_count -= 1
        if self._start_count > 0:
            return

        if self._sim_task is not None:
            self._sim_task.cancel()
            try:
                await self._sim_task
            except asyncio.CancelledError:
                pass
            self._sim_task = None

        if self._ui_task is not None:
            self._ui_task.cancel()
            try:
                await self._ui_task
            except asyncio.CancelledError:
                pass
            self._ui_task = None

        if self._udp_ingestor is not None:
            await self._udp_ingestor.stop()
            self._udp_ingestor = None

        if self._serial_ingestor is not None:
            self._serial_ingestor.stop()
            self._serial_ingestor = None

    async def _on_async_sensor_packet(self, pkt: SensorPacket) -> None:
        await self.ingest_sensor_packet(pkt)

    def _on_thread_sensor_packet(self, pkt: SensorPacket) -> None:
        if self._loop is not None and not self._loop.is_closed():
            asyncio.run_coroutine_threadsafe(self.ingest_sensor_packet(pkt), self._loop)

    async def ingest_pose(self, pkt: PosePacket) -> None:
        now_s = time.time()
        async with self.lock:
            if pkt.mount_preset and pkt.mount_preset != self.pose_mgr.phone_mount_preset:
                presets = self.list_phone_mount_presets()
                if pkt.mount_preset in presets:
                    self.pose_mgr.set_phone_mount_preset(pkt.mount_preset, presets[pkt.mount_preset])
            if pkt.screen_angle_deg is not None:
                self.last_screen_angle_deg = int(pkt.screen_angle_deg)
            self.pose_mgr.ingest_pose_packet(pkt, server_rx_s=now_s)
            self.arcore_tracking_state = pkt.tracking_state
            self.depth_supported = bool(pkt.depth_supported)
            if pkt.battery_pct is not None:
                self.latest_battery_pct = float(pkt.battery_pct)
            self.arcore_rate.tick()

    async def ingest_depth(self, frame: WebXRDepthFrame) -> None:
        arr = np.asarray(frame.depth_m, dtype=np.float32)
        valid = arr[np.isfinite(arr) & (arr > 0.05) & (arr < 10.0)]
        self.depth_supported = True
        self.latest_depth_stats = {
            "t_client_ms": frame.t_client_ms,
            "width": frame.width,
            "height": frame.height,
            "valid_count": int(valid.size),
            "min_m": round(float(np.min(valid)), 3) if valid.size else None,
            "max_m": round(float(np.max(valid)), 3) if valid.size else None,
            "mean_m": round(float(np.mean(valid)), 3) if valid.size else None,
        }

    async def ingest_sensor_packet(self, pkt: SensorPacket) -> dict[str, Any]:
        async with self.lock:
            if isinstance(pkt, ToFPacket):
                if pkt.onboard_pose is not None and not self.is_arcore_connected():
                    op = pkt.onboard_pose
                    q_xyzw = rotmat_to_quat(
                        euler_to_rotmat(
                            math.radians(float(op.roll_deg)),
                            math.radians(float(op.pitch_deg)),
                            float(op.yaw_rad),
                        )
                    )
                    raw_wz = float(op.omega_z_radps)
                    eff_wz = raw_wz if abs(raw_wz) > 1.6 else max(-0.60, min(0.60, raw_wz * 0.375))
                    pose_pkt = PosePacket(
                        seq=pkt.seq,
                        t_client_ms=float(pkt.t_sensor_s) * 1000.0,
                        t_server_s=float(pkt.t_sensor_s),
                        tracking_state="tracking",
                        frame="base_link",
                        pose_source="onboard_slam",
                        position=Vec3(x=float(op.x_m), y=float(op.y_m), z=float(op.z_m)),
                        orientation=QuatXYZW(
                            x=float(q_xyzw[0]),
                            y=float(q_xyzw[1]),
                            z=float(q_xyzw[2]),
                            w=float(q_xyzw[3]),
                        ),
                        omega_z_radps=eff_wz,
                    )
                    self.pose_mgr.ingest_pose_packet(pose_pkt, server_rx_s=float(pkt.t_sensor_s))
                    self.onboard_pose_rate.tick()

                res = self.grid.integrate_tof_packet(pkt, self.pose_mgr)
                if pkt.front_us_mm is not None or pkt.rear_us_mm is not None:
                    self.grid.integrate_ultrasonic_packet(
                        UltrasonicPacket(
                            seq=pkt.seq,
                            t_sensor_s=pkt.t_sensor_s,
                            front_mm=pkt.front_us_mm,
                            rear_mm=pkt.rear_us_mm,
                        ),
                        self.pose_mgr,
                    )
            else:
                res = self.grid.integrate_ultrasonic_packet(pkt, self.pose_mgr)
            self.tof_rate.tick()
            if res.get("accepted"):
                self._map_dirty_event.set()
            return res

    async def zero_home(self, origin_x_m: float = 0.0, origin_y_m: float = 0.0) -> bool:
        async with self.lock:
            applied = self.pose_mgr.zero_home(origin_x=origin_x_m, origin_y=origin_y_m)
        self.trigger_map_push()
        return applied

    async def apply_virtual_wall(self, stroke: VirtualWallStroke) -> int:
        async with self.lock:
            count = self.grid.apply_virtual_wall(stroke)
        self.trigger_map_push()
        return count

    async def reset_map(self) -> None:
        async with self.lock:
            self.grid.reset_map()
        self.trigger_map_push()

    def trigger_map_push(self) -> None:
        self._map_dirty_event.set()

    def is_arcore_connected(self, now_mono: Optional[float] = None) -> bool:
        return bool(self.arcore_clients) or self.arcore_rate.is_recent(now_s=now_mono)

    def is_onboard_pose_connected(self, now_mono: Optional[float] = None) -> bool:
        return self.onboard_pose_rate.is_recent(now_s=now_mono)

    def is_tof_connected(self, now_mono: Optional[float] = None) -> bool:
        return bool(self.tof_clients) or self.tof_rate.is_recent(now_s=now_mono)

    def build_health_payload(self) -> dict[str, Any]:
        now_mono = time.monotonic()
        ar_conn = self.is_arcore_connected(now_mono)
        ob_conn = (not ar_conn) and self.is_onboard_pose_connected(now_mono)
        pose_src = "arcore" if ar_conn else ("onboard_slam" if ob_conn else "none")
        return {
            "ok": True,
            "rover_profile": self.rover_profile,
            "phone_mount_preset": self.pose_mgr.phone_mount_preset,
            "screen_angle_deg": self.last_screen_angle_deg,
            "resolution": round(self.grid.resolution, 4),
            "arcore_connected": ar_conn,
            "arcore_tracking_state": self.arcore_tracking_state if ar_conn else "disconnected",
            "pose_source": pose_src,
            "onboard_pose_connected": ob_conn,
            "onboard_pose_hz": self.onboard_pose_rate.hz(now_mono) if ob_conn else 0.0,
            "tof_connected": self.is_tof_connected(now_mono),
            "arcore_hz": self.arcore_rate.hz(now_mono) if ar_conn else 0.0,
            "tof_hz": self.tof_rate.hz(now_mono) if self.is_tof_connected(now_mono) else 0.0,
            "point_count_3d": self.grid.point_count_3d,
            "https_port": self.https_port,
        }

    def build_map_payload(self, msg_type: Optional[str] = None) -> dict[str, Any]:
        probs = self.grid.get_probabilities()
        cells = np.rint(probs * 100.0).astype(np.int16)
        cells[np.abs(self.grid.log_odds) < 1e-6] = -1
        payload: dict[str, Any] = {
            "ok": True,
            "width_px": self.grid.width_px,
            "height_px": self.grid.height_px,
            "resolution": round(self.grid.resolution, 4),
            "origin_x_m": round(self.grid.origin_x_m, 4),
            "origin_y_m": round(self.grid.origin_y_m, 4),
            "data": cells.ravel().tolist(),
            "virtual_walls": np.flatnonzero(self.grid.virtual_wall_mask).tolist(),
        }
        if msg_type is not None:
            payload["type"] = msg_type
        return payload

    def build_status_frame(self) -> DashboardStatusFrame:
        now_s = time.time()
        now_mono = time.monotonic()
        ar_conn = self.is_arcore_connected(now_mono)
        ob_conn = (not ar_conn) and self.is_onboard_pose_connected(now_mono)
        pose_src = "arcore" if ar_conn else ("onboard_slam" if ob_conn else "none")
        tof_conn = self.is_tof_connected(now_mono)

        pose_x = pose_y = pose_z = 0.0
        roll_deg = pitch_deg = yaw_deg = 0.0
        omega_z = 0.0
        latest = self.pose_mgr.buffer.latest()
        if latest is not None:
            pose_x = float(latest.position[0])
            pose_y = float(latest.position[1])
            pose_z = float(latest.position[2])
            r_rad, p_rad, y_rad = quat_to_euler(latest.quat_xyzw)
            roll_deg = math.degrees(r_rad)
            pitch_deg = math.degrees(p_rad)
            yaw_deg = math.degrees(y_rad)
            omega_z = float(latest.omega_z_radps)

        return DashboardStatusFrame(
            type="state",
            t_server_s=now_s,
            rover_profile=self.rover_profile,
            resolution=self.grid.resolution,
            arcore_connected=ar_conn,
            arcore_tracking_state=self.arcore_tracking_state if ar_conn else "disconnected",
            arcore_hz=self.arcore_rate.hz(now_mono) if ar_conn else 0.0,
            arcore_clock_offset_ms=round(self.pose_mgr.clock_sync.offset_ms, 2),
            pose_source=pose_src,
            onboard_pose_connected=ob_conn,
            onboard_pose_hz=self.onboard_pose_rate.hz(now_mono) if ob_conn else 0.0,
            phone_mount_preset=self.pose_mgr.phone_mount_preset,
            screen_angle_deg=self.last_screen_angle_deg,
            tof_connected=tof_conn,
            tof_hz=self.tof_rate.hz(now_mono) if tof_conn else 0.0,
            tof_accepted_frames=self.grid.tof_accepted_frames,
            tof_rejected_blur=self.grid.tof_rejected_blur,
            tof_rejected_age=self.grid.tof_rejected_age,
            tof_rejected_tracking=self.grid.tof_rejected_tracking,
            pose_x_m=pose_x,
            pose_y_m=pose_y,
            pose_z_m=pose_z,
            pose_roll_deg=roll_deg,
            pose_pitch_deg=pitch_deg,
            pose_yaw_deg=yaw_deg,
            omega_z_radps=omega_z,
            front_us_mm=self.grid.latest_front_us_mm,
            rear_us_mm=self.grid.latest_rear_us_mm,
            tof_grid_mm=list(self.grid.latest_tof_grid_mm),
            tof_status=list(self.grid.latest_tof_status),
            trajectory=[list(pt) for pt in self.grid.trajectory[-1000:]],
            point_count_3d=self.grid.point_count_3d,
            virtual_wall_count=self.grid.virtual_wall_count,
            map_width_px=self.grid.width_px,
            map_height_px=self.grid.height_px,
            map_origin_x_m=self.grid.origin_x_m,
            map_origin_y_m=self.grid.origin_y_m,
            map_stats=self.grid.get_map_stats(include_virtual_walls=True),
        )

    async def _broadcast_ui_text(self, text: str) -> None:
        if not self.ui_clients:
            return
        stale: list[WebSocket] = []
        for ws in list(self.ui_clients):
            try:
                await ws.send_text(text)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.ui_clients.discard(ws)

    async def _ui_broadcast_loop(self) -> None:
        state_interval_s = 1.0 / 12.0
        map_interval_s = 0.5
        last_map_s = 0.0

        while True:
            await asyncio.sleep(state_interval_s)
            if not self.ui_clients:
                self._map_dirty_event.clear()
                continue

            now_mono = time.monotonic()
            async with self.lock:
                state_json = self.build_status_frame().model_dump_json()
                send_map = self._map_dirty_event.is_set() or (now_mono - last_map_s) >= map_interval_s
                map_json: Optional[str] = None
                if send_map:
                    self._map_dirty_event.clear()
                    last_map_s = now_mono
                    map_json = json.dumps(self.build_map_payload(msg_type="map"))

            await self._broadcast_ui_text(state_json)
            if map_json is not None:
                await self._broadcast_ui_text(map_json)

    async def _sim_loop(self) -> None:
        dt_s = 1.0 / 15.0
        sim = SyntheticRoomSimulator(
            rover_profile=self.rover_profile,
            start_time_s=time.time(),
        )
        while True:
            await asyncio.sleep(dt_s)
            sim.rover_profile = self.rover_profile
            sim.t_base_phone = self.pose_mgr.t_base_phone
            sim.t_base_tof = self.pose_mgr.t_base_tof
            sim.t_base_us_front = self.grid.t_base_us_front
            sim.t_base_us_rear = self.grid.t_base_us_rear

            pose_pkt, tof_pkt, _ = sim.step(dt_s=dt_s)
            now_s = time.time()
            pose_pkt.t_server_s = now_s
            tof_pkt.t_sensor_s = now_s

            if not self.arcore_clients:
                await self.ingest_pose(pose_pkt)
            await self.ingest_sensor_packet(tof_pkt)


def _export_response_payload(result: Any) -> dict[str, Any]:
    payload = result.model_dump()
    urls: dict[str, str] = {
        "pgm": f"/exports/{Path(result.pgm_path).name}",
        "yaml": f"/exports/{Path(result.yaml_path).name}",
    }
    if result.ply_path:
        urls["ply"] = f"/exports/{Path(result.ply_path).name}"
    if result.overlay_2wd_path:
        urls["overlay_2wd"] = f"/exports/{Path(result.overlay_2wd_path).name}"
    if result.overlay_mecanum_path:
        urls["overlay_mecanum"] = f"/exports/{Path(result.overlay_mecanum_path).name}"
    payload["download_urls"] = urls
    return payload


def create_app(
    rover_profile: Optional[Literal["2wd", "mecanum"]] = None,
    tof_source: Optional[str] = None,
    https_port: Optional[int] = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    exports_dir: Path = DEFAULT_EXPORTS_DIR,
) -> FastAPI:
    env_profile = (rover_profile or os.environ.get("ROVER_PROFILE", "2wd")).strip().lower()
    if env_profile not in ("2wd", "mecanum"):
        env_profile = "2wd"
    env_tof = tof_source if tof_source is not None else os.environ.get("ROVER_TOF_SOURCE", "none")

    if https_port is None:
        raw_https = os.environ.get("ROVER_HTTPS_PORT", "8444").strip()
        try:
            https_port = int(raw_https) if raw_https else 8444
        except ValueError:
            https_port = 8444

    hub = MapperHub(
        rover_profile=env_profile,  # type: ignore[arg-type]
        config_path=config_path,
        exports_dir=exports_dir,
        tof_source=env_tof,
        https_port=https_port,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await hub.start()
        try:
            yield
        finally:
            await hub.stop()

    application = FastAPI(title="Rover VIO + 8x8 ToF Mapper", lifespan=lifespan)
    application.state.hub = hub

    if STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/")
    @application.get("/dashboard")
    async def serve_dashboard() -> FileResponse:
        path = STATIC_DIR / "dashboard.html"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="dashboard.html not found")
        return FileResponse(str(path), media_type="text/html")

    @application.get("/arcore")
    async def serve_arcore() -> FileResponse:
        path = STATIC_DIR / "arcore.html"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="arcore.html not found")
        return FileResponse(str(path), media_type="text/html")

    @application.get("/exports/{filename}")
    async def download_export(filename: str) -> FileResponse:
        if not filename or "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid export filename")
        exports_root = hub.exports_dir.resolve()
        candidate = (exports_root / filename).resolve()
        if candidate.parent != exports_root:
            raise HTTPException(status_code=403, detail="Access denied")
        if candidate.suffix.lower() not in ALLOWED_EXPORT_SUFFIXES:
            raise HTTPException(status_code=400, detail="Unsupported export file extension")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="Export file not found")
        return FileResponse(path=str(candidate), filename=candidate.name)

    @application.get("/api/health")
    async def api_health() -> dict[str, Any]:
        async with hub.lock:
            return hub.build_health_payload()

    @application.get("/api/map")
    async def api_map() -> dict[str, Any]:
        async with hub.lock:
            return hub.build_map_payload()

    @application.post("/api/zero_home")
    async def api_zero_home(req: ZeroHomeRequest = Body(default_factory=ZeroHomeRequest)) -> dict[str, Any]:
        applied = await hub.zero_home(origin_x_m=req.origin_x_m, origin_y_m=req.origin_y_m)
        return {
            "ok": True,
            "applied": applied,
            "origin_x_m": req.origin_x_m,
            "origin_y_m": req.origin_y_m,
        }

    @application.post("/api/virtual_wall")
    async def api_virtual_wall(stroke: VirtualWallStroke) -> dict[str, Any]:
        count = await hub.apply_virtual_wall(stroke)
        async with hub.lock:
            map_payload = hub.build_map_payload(msg_type="map")
        return {
            "ok": True,
            "virtual_wall_count": count,
            "map": map_payload,
        }

    @application.post("/api/profile")
    async def api_profile(req: ProfileSwitchRequest) -> dict[str, Any]:
        async with hub.lock:
            hub.set_rover_profile(req.rover_profile)
        hub.trigger_map_push()
        return {"ok": True, "rover_profile": hub.rover_profile}

    @application.post("/api/phone_preset")
    async def api_phone_preset(req: PhonePresetRequest) -> dict[str, Any]:
        async with hub.lock:
            try:
                chosen = hub.set_phone_mount_preset(req.preset)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            available = list(hub.list_phone_mount_presets().keys())
        hub.trigger_map_push()
        return {"ok": True, "preset": chosen, "available": available}

    @application.post("/api/reset_map")
    async def api_reset_map() -> dict[str, Any]:
        await hub.reset_map()
        return {"ok": True}

    @application.post("/api/export")
    async def api_export(req: MapExportRequest = Body(default_factory=MapExportRequest)) -> dict[str, Any]:
        if req.resolution < DEFAULT_MAP_RESOLUTION_M * 0.5:  # < 0.01 m/px guard
            raise HTTPException(status_code=422, detail="Resolution < 0.01 m/px is rejected.")
        try:
            async with hub.lock:
                result = hub.exporter.export(hub.grid, request=req)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _export_response_payload(result)

    @application.websocket("/ws/arcore")
    async def ws_arcore(ws: WebSocket) -> None:
        await ws.accept()
        hub.arcore_clients.add(ws)
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                msg_type = msg.get("type")

                if msg_type == "clock_sync":
                    t1_ms = time.time() * 1000.0
                    req = ClockSyncRequest.model_validate(msg)
                    resp = ClockSyncResponse(
                        t0_client_ms=req.t0_client_ms,
                        t1_server_ms=t1_ms,
                        t2_server_ms=time.time() * 1000.0,
                    )
                    await ws.send_text(resp.model_dump_json())
                elif msg_type == "pose":
                    pkt = PosePacket.model_validate(msg)
                    await hub.ingest_pose(pkt)
                elif msg_type == "depth":
                    frame = WebXRDepthFrame.model_validate(msg)
                    await hub.ingest_depth(frame)
                elif msg_type == "zero_home":
                    zh = ZeroHomeRequest.model_validate(msg)
                    applied = await hub.zero_home(origin_x_m=zh.origin_x_m, origin_y_m=zh.origin_y_m)
                    await ws.send_text(json.dumps({"type": "zero_home_ack", "ok": True, "applied": applied}))
        except WebSocketDisconnect:
            pass
        finally:
            hub.arcore_clients.discard(ws)
            if not hub.arcore_clients and not hub.arcore_rate.is_recent():
                hub.arcore_tracking_state = "disconnected"

    @application.websocket("/ws/tof")
    async def ws_tof(ws: WebSocket) -> None:
        await ws.accept()
        hub.tof_clients.add(ws)
        try:
            while True:
                data = await ws.receive()
                if data.get("type") == "websocket.disconnect":
                    break
                pkt: Optional[SensorPacket] = None
                rx_s = time.time()
                if data.get("text") is not None:
                    try:
                        pkt = parse_json_sensor_packet(data["text"], rx_time_s=rx_s)
                    except Exception:
                        pkt = None
                elif data.get("bytes") is not None:
                    pkt = parse_udp_datagram(
                        data["bytes"],
                        rx_time_s=rx_s,
                        rover_profile=hub.rover_profile,
                    )
                if pkt is not None:
                    await hub.ingest_sensor_packet(pkt)
        except WebSocketDisconnect:
            pass
        finally:
            hub.tof_clients.discard(ws)

    @application.websocket("/ws/ui")
    async def ws_ui(ws: WebSocket) -> None:
        await ws.accept()
        hub.ui_clients.add(ws)
        try:
            async with hub.lock:
                init_state = hub.build_status_frame().model_dump_json()
                init_map = json.dumps(hub.build_map_payload(msg_type="map"))
            await ws.send_text(init_state)
            await ws.send_text(init_map)

            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                msg_type = msg.get("type")
                if msg_type == "virtual_wall":
                    stroke = VirtualWallStroke.model_validate(msg)
                    await hub.apply_virtual_wall(stroke)
                elif msg_type == "zero_home":
                    zh = ZeroHomeRequest.model_validate(msg)
                    await hub.zero_home(origin_x_m=zh.origin_x_m, origin_y_m=zh.origin_y_m)
                elif msg_type == "export_map":
                    req = MapExportRequest.model_validate(msg)
                    async with hub.lock:
                        result = hub.exporter.export(hub.grid, request=req)
                    out = _export_response_payload(result)
                    out["type"] = "export_result"
                    await ws.send_text(json.dumps(out))
                elif msg_type == "reset_map":
                    await hub.reset_map()
                elif msg_type == "profile":
                    prof = ProfileSwitchRequest.model_validate(msg)
                    async with hub.lock:
                        hub.set_rover_profile(prof.rover_profile)
                    hub.trigger_map_push()
        except WebSocketDisconnect:
            pass
        finally:
            hub.ui_clients.discard(ws)

    return application


app = create_app()


async def _serve_dual(
    application: FastAPI,
    host: str,
    http_port: int,
    https_port: int,
    cert_dir: Path,
) -> None:
    servers: list[uvicorn.Server] = []
    http_cfg = uvicorn.Config(application, host=host, port=http_port, log_level="info")
    servers.append(uvicorn.Server(http_cfg))

    if https_port > 0:
        cert_path, key_path = ensure_self_signed_cert(cert_dir)
        logger.info("HTTPS/WSS cert ready at %s", cert_path)
        https_cfg = uvicorn.Config(
            application,
            host=host,
            port=https_port,
            ssl_certfile=str(cert_path),
            ssl_keyfile=str(key_path),
            log_level="info",
        )
        servers.append(uvicorn.Server(https_cfg))

    await asyncio.gather(*(srv.serve() for srv in servers))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Rover VIO + 8x8 ToF Mapping Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8443, help="Primary HTTP/WS port (default: 8443)")
    parser.add_argument("--https-port", type=int, default=8444, help="Fallback HTTPS/WSS port (0 to disable)")
    parser.add_argument("--rover", choices=["2wd", "mecanum"], default="2wd", help="Rover profile (default: 2wd)")
    parser.add_argument(
        "--tof-source",
        default="none",
        help="ToF ingestor source: none|ws|sim|udp[:port]|serial:<port>[@baud]",
    )
    parser.add_argument("--cert-dir", type=Path, default=DEFAULT_CERT_DIR, help="TLS self-signed cert cache dir")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")

    application = create_app(
        rover_profile=args.rover,
        tof_source=args.tof_source,
        https_port=args.https_port,
    )
    try:
        asyncio.run(
            _serve_dual(
                application=application,
                host=args.host,
                http_port=args.port,
                https_port=args.https_port,
                cert_dir=args.cert_dir,
            )
        )
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
