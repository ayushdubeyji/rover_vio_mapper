"""Modular ToF/Ultrasonic ingestors: ESP32 UDP (222B/16B & JSON), WebSocket, USB Serial, ROS2 shim, and SyntheticRoomSimulator."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import math
import socket
import struct
import threading
import time
from typing import Any, Awaitable, Callable, Literal, Optional, Union

import numpy as np

from contracts.schemas import OnboardPoseHint, PosePacket, QuatXYZW, ToFPacket, UltrasonicPacket, Vec3
from mapper.transforms import (
    Transform3D,
    euler_to_rotmat,
    get_vl53l5cx_ray_lut,
    quat_to_euler,
    rotmat_to_quat,
)

ROVER2WD_SOF0 = 0xA5
ROVER2WD_SOF1 = 0x5A
ROVER2WD_ESPNOW_MAGIC = 0xA7
ROVER2WD_UDP_TELEM_PORT = 14551
ROVER2WD_TOF_INVALID_MM = 4000

PKT_ROVER_TO_PC_TELEM = 0x10
PKT_ROVER_TO_PC_AUX = 0x11
PKT_ESPNOW_ROVER_AUX = 0xE4

STATUS_TOF_OK = 1 << 0
STATUS_IMU_OK = 1 << 1
AUX_SENS_US_REAR = 1 << 0
AUX_SENS_US_FRONT = 1 << 2

TELEM_STRUCT = struct.Struct("<BBBBIIBBBB5f2i2h10fHBB64HH")
AUX_STRUCT = struct.Struct("<BBHHHHBBHH")

assert TELEM_STRUCT.size == 222
assert AUX_STRUCT.size == 16

SensorPacket = Union[ToFPacket, UltrasonicPacket]
PacketCallback = Callable[[SensorPacket], Union[None, Awaitable[None]]]


def crc16_ccitt(data: bytes) -> int:
    """CRC16-CCITT (poly 0x1021, init 0xFFFF, no reflection, no final XOR)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def decode_rover_telemetry_222b(
    data: bytes,
    rx_time_s: Optional[float] = None,
    rover_profile: Literal["2wd", "mecanum"] = "2wd",
) -> Optional[ToFPacket]:
    """Decode 222-byte RoverToPcTelemetry packet into a ToFPacket if CRC16 and header match."""
    if len(data) != TELEM_STRUCT.size:
        return None
    if data[0] != ROVER2WD_SOF0 or data[1] != ROVER2WD_SOF1 or data[2] != PKT_ROVER_TO_PC_TELEM:
        return None
    fields = TELEM_STRUCT.unpack(data)
    if crc16_ccitt(data[:-2]) != fields[-1]:
        return None

    seq = int(fields[4])
    timestamp_ms = int(fields[5])
    status_flags = int(fields[7])
    raw_res = int(fields[9])
    res: Literal[16, 64] = 16 if raw_res == 16 else 64
    tof_mm = [float(v) for v in fields[32 : 32 + res]]

    tof_ok = bool(status_flags & STATUS_TOF_OK)
    if tof_ok:
        statuses = [5 if 15.0 <= d < float(ROVER2WD_TOF_INVALID_MM) else 255 for d in tof_mm]
    else:
        statuses = [255] * res

    odom_x_m = float(fields[10])
    odom_y_m = float(fields[11])
    odom_yaw_rad = float(fields[12])
    imu_ok = bool(status_flags & STATUS_IMU_OK)
    roll_deg = 0.0
    pitch_deg = 0.0
    if imu_ok:
        qw, qx, qy, qz = float(fields[19]), float(fields[20]), float(fields[21]), float(fields[22])
        r_rad, p_rad, _ = quat_to_euler((qx, qy, qz, qw))
        roll_deg = math.degrees(r_rad)
        pitch_deg = math.degrees(p_rad)
    gyro_z_radps = float(fields[25])

    t_sensor_s = float(rx_time_s) if rx_time_s is not None else float(timestamp_ms) * 0.001
    return ToFPacket(
        seq=seq,
        t_sensor_s=t_sensor_s,
        rover_profile=rover_profile,
        resolution=res,
        distances_mm=tof_mm,
        target_status=statuses,
        onboard_pose=OnboardPoseHint(
            x_m=odom_x_m if math.isfinite(odom_x_m) else 0.0,
            y_m=odom_y_m if math.isfinite(odom_y_m) else 0.0,
            z_m=0.0,
            roll_deg=roll_deg if math.isfinite(roll_deg) else 0.0,
            pitch_deg=pitch_deg if math.isfinite(pitch_deg) else 0.0,
            yaw_rad=odom_yaw_rad if math.isfinite(odom_yaw_rad) else 0.0,
            omega_z_radps=gyro_z_radps if math.isfinite(gyro_z_radps) else 0.0,
        ),
    )


def decode_rover_aux_16b(
    data: bytes,
    rx_time_s: Optional[float] = None,
) -> Optional[UltrasonicPacket]:
    """Decode 16-byte RoverToAuxSensors packet into an UltrasonicPacket."""
    if len(data) != AUX_STRUCT.size:
        return None
    if data[0] not in (ROVER2WD_SOF0, ROVER2WD_ESPNOW_MAGIC):
        return None
    if data[1] not in (PKT_ROVER_TO_PC_AUX, PKT_ESPNOW_ROVER_AUX):
        return None
    fields = AUX_STRUCT.unpack(data)
    if crc16_ccitt(data[:-2]) != fields[-1]:
        return None

    seq = int(fields[2])
    rear_raw = int(fields[3])
    front_raw = int(fields[4])  # side_left_mm carries front_us_mm per AUX_SENS_US_FRONT
    sensor_mask = int(fields[6])

    front_mm = (
        float(front_raw)
        if (sensor_mask & AUX_SENS_US_FRONT) and 15 <= front_raw < ROVER2WD_TOF_INVALID_MM
        else None
    )
    rear_mm = (
        float(rear_raw)
        if (sensor_mask & AUX_SENS_US_REAR) and 15 <= rear_raw < ROVER2WD_TOF_INVALID_MM
        else None
    )
    t_sensor_s = float(rx_time_s) if rx_time_s is not None else time.time()
    return UltrasonicPacket(
        seq=seq,
        t_sensor_s=t_sensor_s,
        front_mm=front_mm,
        rear_mm=rear_mm,
    )


def parse_json_sensor_packet(
    payload: str | bytes | dict[str, Any],
    rx_time_s: Optional[float] = None,
) -> Optional[SensorPacket]:
    """Parse JSON payload into ToFPacket or UltrasonicPacket."""
    if isinstance(payload, bytes):
        obj = json.loads(payload.decode("utf-8"))
    elif isinstance(payload, str):
        obj = json.loads(payload)
    else:
        obj = dict(payload)

    pkt_type = obj.get("type")
    if pkt_type == "ultrasonic" or ("front_mm" in obj and "distances_mm" not in obj):
        if "t_sensor_s" not in obj:
            obj["t_sensor_s"] = float(rx_time_s) if rx_time_s is not None else time.time()
        return UltrasonicPacket.model_validate(obj)
    if pkt_type == "tof" or "distances_mm" in obj:
        if "t_sensor_s" not in obj:
            obj["t_sensor_s"] = float(rx_time_s) if rx_time_s is not None else time.time()
        return ToFPacket.model_validate(obj)
    return None


def parse_udp_datagram(
    data: bytes,
    rx_time_s: Optional[float] = None,
    rover_profile: Literal["2wd", "mecanum"] = "2wd",
) -> Optional[SensorPacket]:
    """Decode binary (222B/16B) or JSON UDP datagram into ToFPacket or UltrasonicPacket."""
    if not data:
        return None
    if len(data) == TELEM_STRUCT.size and data[0] == ROVER2WD_SOF0 and data[1] == ROVER2WD_SOF1:
        return decode_rover_telemetry_222b(data, rx_time_s=rx_time_s, rover_profile=rover_profile)
    if len(data) == AUX_STRUCT.size and data[0] in (ROVER2WD_SOF0, ROVER2WD_ESPNOW_MAGIC):
        return decode_rover_aux_16b(data, rx_time_s=rx_time_s)
    if data.lstrip().startswith(b"{"):
        try:
            return parse_json_sensor_packet(data, rx_time_s=rx_time_s)
        except Exception:
            return None
    return None


class SerialStreamParser:
    """Incremental stream parser supporting 0xA5 0x5A binary frames and newline-delimited JSON."""

    def __init__(self, rover_profile: Literal["2wd", "mecanum"] = "2wd") -> None:
        self.rover_profile: Literal["2wd", "mecanum"] = rover_profile
        self._buf = bytearray()

    def feed(self, chunk: bytes, rx_time_s: Optional[float] = None) -> list[SensorPacket]:
        if not chunk:
            return []
        self._buf.extend(chunk)
        out: list[SensorPacket] = []

        while self._buf:
            b0 = self._buf[0]
            # 16B Aux frame: (0xA5, 0x11) or (0xA7, 0xE4)
            if len(self._buf) >= 2 and (
                (b0 == ROVER2WD_SOF0 and self._buf[1] == PKT_ROVER_TO_PC_AUX)
                or (b0 == ROVER2WD_ESPNOW_MAGIC and self._buf[1] == PKT_ESPNOW_ROVER_AUX)
            ):
                need = AUX_STRUCT.size
                if len(self._buf) < need:
                    break
                raw = bytes(self._buf[:need])
                pkt = decode_rover_aux_16b(raw, rx_time_s=rx_time_s)
                if pkt is not None:
                    out.append(pkt)
                    del self._buf[:need]
                else:
                    del self._buf[0]
                continue

            # 222B Telemetry frame (or future 0xA5 0x5A frame)
            if len(self._buf) >= 2 and b0 == ROVER2WD_SOF0 and self._buf[1] == ROVER2WD_SOF1:
                if len(self._buf) < 4:
                    break
                pkt_type = self._buf[2]
                if pkt_type == PKT_ROVER_TO_PC_TELEM:
                    need = TELEM_STRUCT.size
                    if len(self._buf) < need:
                        break
                    raw = bytes(self._buf[:need])
                    pkt = decode_rover_telemetry_222b(raw, rx_time_s=rx_time_s, rover_profile=self.rover_profile)
                    if pkt is not None:
                        out.append(pkt)
                        del self._buf[:need]
                    else:
                        del self._buf[0]
                    continue
                if pkt_type == PKT_ROVER_TO_PC_AUX:
                    need = AUX_STRUCT.size
                    if len(self._buf) < need:
                        break
                    raw = bytes(self._buf[:need])
                    pkt = decode_rover_aux_16b(raw, rx_time_s=rx_time_s)
                    if pkt is not None:
                        out.append(pkt)
                        del self._buf[:need]
                    else:
                        del self._buf[0]
                    continue
                del self._buf[0]
                continue

            # Find earliest possible binary header or JSON newline
            candidates = [
                self._buf.find(bytes([ROVER2WD_SOF0, ROVER2WD_SOF1])),
                self._buf.find(bytes([ROVER2WD_SOF0, PKT_ROVER_TO_PC_AUX])),
                self._buf.find(bytes([ROVER2WD_ESPNOW_MAGIC, PKT_ESPNOW_ROVER_AUX])),
            ]
            sof_positions = [p for p in candidates if p != -1]
            sof_idx = min(sof_positions) if sof_positions else -1
            nl_idx = self._buf.find(b"\n")

            if nl_idx != -1 and (sof_idx == -1 or nl_idx < sof_idx):
                line = bytes(self._buf[:nl_idx]).strip()
                del self._buf[: nl_idx + 1]
                if line.startswith(b"{"):
                    try:
                        pkt = parse_json_sensor_packet(line, rx_time_s=rx_time_s)
                        if pkt is not None:
                            out.append(pkt)
                    except Exception:
                        pass
                continue

            if sof_idx > 0:
                del self._buf[:sof_idx]
                continue

            if sof_idx == 0:
                break

            if len(self._buf) > 8192:
                del self._buf[:-1]
            break

        return out


class UdpToFIngestor:
    """Asyncio/threaded UDP listener on port 14551 accepting 222B/16B binary or JSON packets."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = ROVER2WD_UDP_TELEM_PORT,
        rover_profile: Literal["2wd", "mecanum"] = "2wd",
        on_packet: Optional[PacketCallback] = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.rover_profile: Literal["2wd", "mecanum"] = rover_profile
        self.on_packet = on_packet
        self._transport: Optional[asyncio.DatagramTransport] = None
        self._queue: asyncio.Queue[SensorPacket] = asyncio.Queue(maxsize=256)

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        ingestor = self

        class _Proto(asyncio.DatagramProtocol):
            def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
                pkt = parse_udp_datagram(data, rx_time_s=time.time(), rover_profile=ingestor.rover_profile)
                if pkt is None:
                    return
                if ingestor.on_packet is not None:
                    res = ingestor.on_packet(pkt)
                    if asyncio.iscoroutine(res):
                        loop.create_task(res)
                else:
                    try:
                        ingestor._queue.put_nowait(pkt)
                    except asyncio.QueueFull:
                        _ = ingestor._queue.get_nowait()
                        ingestor._queue.put_nowait(pkt)

        self._transport, _ = await loop.create_datagram_endpoint(
            _Proto,
            local_addr=(self.host, self.port),
            family=socket.AF_INET,
        )

    async def stop(self) -> None:
        if self._transport is not None:
            self._transport.close()
            self._transport = None

    async def next_packet(self) -> SensorPacket:
        return await self._queue.get()


class WebSocketToFIngestor:
    """Helper/client for /ws/tof JSON packets."""

    def __init__(self, url: Optional[str] = None, on_packet: Optional[PacketCallback] = None) -> None:
        self.url = url
        self.on_packet = on_packet
        self._stop_event = asyncio.Event()

    @staticmethod
    def parse_message(raw: str | bytes, rx_time_s: Optional[float] = None) -> Optional[SensorPacket]:
        return parse_json_sensor_packet(raw, rx_time_s=rx_time_s)

    async def run_client(self) -> None:
        if not self.url:
            raise ValueError("WebSocket URL is required for run_client().")
        import websockets

        self._stop_event.clear()
        async with websockets.connect(self.url) as ws:
            while not self._stop_event.is_set():
                msg = await ws.recv()
                pkt = self.parse_message(msg, rx_time_s=time.time())
                if pkt is not None and self.on_packet is not None:
                    res = self.on_packet(pkt)
                    if asyncio.iscoroutine(res):
                        await res

    def stop(self) -> None:
        self._stop_event.set()


class SerialToFIngestor:
    """Threaded USB Serial reader supporting 0xA5 0x5A binary frames and JSON lines via pyserial."""

    def __init__(
        self,
        port: str,
        baudrate: int = 921600,
        rover_profile: Literal["2wd", "mecanum"] = "2wd",
        on_packet: Optional[Callable[[SensorPacket], None]] = None,
    ) -> None:
        self.port = port
        self.baudrate = int(baudrate)
        self.rover_profile: Literal["2wd", "mecanum"] = rover_profile
        self.on_packet = on_packet
        self._parser = SerialStreamParser(rover_profile=rover_profile)
        self._stop_flag = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._run, name="SerialToFIngestor", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 1.0) -> None:
        self._stop_flag.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None

    def _run(self) -> None:
        import serial

        with serial.Serial(self.port, self.baudrate, timeout=0.05) as ser:
            while not self._stop_flag.is_set():
                waiting = ser.in_waiting
                chunk = ser.read(waiting if waiting > 0 else 1)
                if not chunk:
                    continue
                for pkt in self._parser.feed(chunk, rx_time_s=time.time()):
                    if self.on_packet is not None:
                        self.on_packet(pkt)


class Ros2BridgeIngestor:
    """Optional ROS2 topic bridge shim (safe no-op import on systems without rclpy)."""

    def __init__(
        self,
        tof_topic: str = "/tof/grid",
        front_us_topic: str = "/ultrasonic/front",
        rear_us_topic: str = "/ultrasonic/rear",
        rover_profile: Literal["2wd", "mecanum"] = "2wd",
        on_packet: Optional[Callable[[SensorPacket], None]] = None,
    ) -> None:
        self.tof_topic = tof_topic
        self.front_us_topic = front_us_topic
        self.rear_us_topic = rear_us_topic
        self.rover_profile: Literal["2wd", "mecanum"] = rover_profile
        self.on_packet = on_packet
        self._seq = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        try:
            import rclpy  # type: ignore  # noqa: F401
            self.available = True
        except ImportError:
            self.available = False

    def start(self) -> None:
        if not self.available:
            raise RuntimeError("ROS2 (rclpy) is not available in this Python environment.")
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._spin_ros, name="Ros2BridgeIngestor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _spin_ros(self) -> None:
        import rclpy  # type: ignore
        from rclpy.node import Node  # type: ignore
        from sensor_msgs.msg import Range  # type: ignore
        from std_msgs.msg import Float32MultiArray  # type: ignore

        rclpy.init(args=None)
        node = Node("rover_vio_mapper_bridge")
        parent = self

        def _on_tof(msg: Any) -> None:
            data = [float(v) for v in msg.data]
            if len(data) not in (16, 64):
                return
            res: Literal[16, 64] = 16 if len(data) == 16 else 64
            parent._seq += 1
            statuses = [5 if 15.0 <= d < float(ROVER2WD_TOF_INVALID_MM) else 255 for d in data]
            pkt = ToFPacket(
                seq=parent._seq,
                t_sensor_s=time.time(),
                rover_profile=parent.rover_profile,
                resolution=res,
                distances_mm=data,
                target_status=statuses,
            )
            if parent.on_packet:
                parent.on_packet(pkt)

        def _on_range(side: str):
            def _cb(msg: Any) -> None:
                parent._seq += 1
                dist_mm = float(msg.range) * 1000.0
                pkt = UltrasonicPacket(
                    seq=parent._seq,
                    t_sensor_s=time.time(),
                    front_mm=dist_mm if side == "front" else None,
                    rear_mm=dist_mm if side == "rear" else None,
                )
                if parent.on_packet:
                    parent.on_packet(pkt)
            return _cb

        node.create_subscription(Float32MultiArray, self.tof_topic, _on_tof, 10)
        node.create_subscription(Range, self.front_us_topic, _on_range("front"), 10)
        node.create_subscription(Range, self.rear_us_topic, _on_range("rear"), 10)

        try:
            while self._running and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.05)
        finally:
            node.destroy_node()
            rclpy.shutdown()


@dataclass(frozen=True)
class AABB:
    """Axis-aligned 3D bounding box for deterministic SyntheticRoomSimulator raycasting."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float


def _ray_aabb_intersect(origin: np.ndarray, direction: np.ndarray, box: AABB) -> Optional[float]:
    """Slab ray-AABB intersection; returns hit distance > 0 or None."""
    t_min = 0.0
    t_max = 1e6
    bounds_min = (box.x_min, box.y_min, box.z_min)
    bounds_max = (box.x_max, box.y_max, box.z_max)
    for axis in range(3):
        o = float(origin[axis])
        d = float(direction[axis])
        b0 = bounds_min[axis]
        b1 = bounds_max[axis]
        if abs(d) < 1e-12:
            if o < b0 or o > b1:
                return None
        else:
            inv_d = 1.0 / d
            t1 = (b0 - o) * inv_d
            t2 = (b1 - o) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return None
    return t_min if t_min > 1e-4 else None


class SyntheticRoomSimulator:
    """Deterministic 6-DOF ARCore + VL53L5CX 8x8 + Dual Ultrasonic room simulator for headless testing."""

    def __init__(
        self,
        rover_profile: Literal["2wd", "mecanum"] = "2wd",
        room_half_extent_m: float = 2.0,
        resolution: Literal[16, 64] = 64,
        pose_frame: Literal["arcore_opengl", "ros_rep103"] = "arcore_opengl",
        t_base_phone: Optional[Transform3D] = None,
        t_base_tof: Optional[Transform3D] = None,
        start_time_s: float = 1000.0,
    ) -> None:
        self.rover_profile: Literal["2wd", "mecanum"] = rover_profile
        self.room_half_extent_m = float(room_half_extent_m)
        self.resolution: Literal[16, 64] = resolution
        self.pose_frame: Literal["arcore_opengl", "ros_rep103"] = pose_frame
        self.t_base_phone = t_base_phone or Transform3D.from_xyz_rpy(0.0, 0.0, 0.18, 0.0, 0.0, 0.0)
        self.t_base_tof = t_base_tof or Transform3D.from_xyz_rpy(0.090, 0.0, 0.155, 0.0, 0.0, 0.0)
        self.t_base_us_front = Transform3D.from_xyz_rpy(0.105, 0.0, 0.075, 0.0, 0.0, 0.0)
        self.t_base_us_rear = Transform3D.from_xyz_rpy(-0.105, 0.0, 0.075, 0.0, 0.0, math.pi)
        self.t_s = float(start_time_s)
        self.seq = 0

        e = self.room_half_extent_m
        wall_t = 0.10
        wall_h = 2.20
        self.obstacles: list[AABB] = [
            # Perimeter walls
            AABB(e, e + wall_t, -e - wall_t, e + wall_t, 0.0, wall_h),
            AABB(-e - wall_t, -e, -e - wall_t, e + wall_t, 0.0, wall_h),
            AABB(-e, e, e, e + wall_t, 0.0, wall_h),
            AABB(-e, e, -e - wall_t, -e, 0.0, wall_h),
            # Interior low obstacle block (detectable by both ToF and 7.5 cm ultrasonic)
            AABB(0.95, 1.35, -0.35, 0.35, 0.0, 0.30),
            # Interior tall pillar
            AABB(-1.20, -0.85, 0.70, 1.05, 0.0, 1.20),
        ]
        # Perimeter & interior planes: floor z=0, ceiling z=2.2
        self._ray_lut = get_vl53l5cx_ray_lut(self.resolution)

    def _cast_ray(self, origin: np.ndarray, direction: np.ndarray) -> float:
        best = float(ROVER2WD_TOF_INVALID_MM) * 0.001
        for box in self.obstacles:
            d = _ray_aabb_intersect(origin, direction, box)
            if d is not None and d < best:
                best = d
        # Floor z = 0.0
        if direction[2] < -1e-6:
            d_floor = (0.0 - float(origin[2])) / float(direction[2])
            if 1e-4 < d_floor < best:
                best = d_floor
        # Ceiling z = 2.2
        elif direction[2] > 1e-6:
            d_ceil = (2.2 - float(origin[2])) / float(direction[2])
            if 1e-4 < d_ceil < best:
                best = d_ceil
        return best

    def _pose_at_time(self, elapsed_s: float) -> tuple[np.ndarray, float, float, float, float]:
        """Deterministic smooth patrol loop inside [-0.7, +0.7] avoiding interior obstacles."""
        omega = 0.30  # rad/s (< 0.65 rad/s blur gate)
        theta = omega * elapsed_s
        r = 0.55
        x = r * math.cos(theta) - 0.15
        y = r * math.sin(theta)
        # Tangent heading + slight sinusoidal pitch/roll (<= 2 deg) to exercise 6-DOF compensation
        yaw = math.atan2(math.cos(theta), -math.sin(theta))
        roll = 0.02 * math.sin(2.0 * theta)
        pitch = 0.02 * math.cos(2.0 * theta)
        return np.array([x, y, 0.0], dtype=np.float64), roll, pitch, yaw, omega

    def step(
        self,
        dt_s: float = 1.0 / 15.0,
        tracking_state: Literal["tracking", "limited", "lost", "initializing"] = "tracking",
        override_omega_z: Optional[float] = None,
    ) -> tuple[PosePacket, ToFPacket, UltrasonicPacket]:
        """Advance simulation by dt_s and emit synchronized (PosePacket, ToFPacket, UltrasonicPacket)."""
        self.seq += 1
        self.t_s += float(dt_s)
        elapsed = self.seq * float(dt_s)

        pos_base, roll, pitch, yaw, omega_z = self._pose_at_time(elapsed)
        if override_omega_z is not None:
            omega_z = float(override_omega_z)

        t_world_base = Transform3D(
            translation=pos_base,
            rotation=euler_to_rotmat(roll, pitch, yaw),
        )
        t_world_phone = t_world_base @ self.t_base_phone
        t_world_tof = t_world_base @ self.t_base_tof

        p_ros = t_world_phone.translation
        q_ros = rotmat_to_quat(t_world_phone.rotation)

        if self.pose_frame == "arcore_opengl":
            pos_out = Vec3(x=float(-p_ros[1]), y=float(p_ros[2]), z=float(-p_ros[0]))
            quat_out = QuatXYZW(
                x=float(-q_ros[1]),
                y=float(q_ros[2]),
                z=float(-q_ros[0]),
                w=float(q_ros[3]),
            )
        else:
            pos_out = Vec3(x=float(p_ros[0]), y=float(p_ros[1]), z=float(p_ros[2]))
            quat_out = QuatXYZW(
                x=float(q_ros[0]),
                y=float(q_ros[1]),
                z=float(q_ros[2]),
                w=float(q_ros[3]),
            )

        pose_pkt = PosePacket(
            seq=self.seq,
            t_client_ms=self.t_s * 1000.0,
            t_server_s=self.t_s,
            tracking_state=tracking_state,
            frame=self.pose_frame,
            position=pos_out,
            orientation=quat_out,
            omega_z_radps=omega_z,
        )

        # Raycast ToF
        rays_world = self._ray_lut @ t_world_tof.rotation.T
        distances_mm: list[float] = []
        statuses: list[int] = []
        for ray in rays_world:
            d_m = self._cast_ray(t_world_tof.translation, ray)
            if 0.08 <= d_m <= 3.50:
                distances_mm.append(round(d_m * 1000.0, 1))
                statuses.append(5)
            else:
                distances_mm.append(float(ROVER2WD_TOF_INVALID_MM))
                statuses.append(255)

        # Raycast Front (0 deg) & Rear (180 deg) Ultrasonics
        t_front = t_world_base @ self.t_base_us_front
        d_front_m = self._cast_ray(t_front.translation, t_front.rotation[:, 0])
        front_mm = round(d_front_m * 1000.0, 1) if 0.04 <= d_front_m <= 2.50 else None

        t_rear = t_world_base @ self.t_base_us_rear
        d_rear_m = self._cast_ray(t_rear.translation, t_rear.rotation[:, 0])
        rear_mm = round(d_rear_m * 1000.0, 1) if 0.04 <= d_rear_m <= 2.50 else None

        tof_pkt = ToFPacket(
            seq=self.seq,
            t_sensor_s=self.t_s,
            rover_profile=self.rover_profile,
            resolution=self.resolution,
            distances_mm=distances_mm,
            target_status=statuses,
            front_us_mm=front_mm,
            rear_us_mm=rear_mm,
        )
        us_pkt = UltrasonicPacket(
            seq=self.seq,
            t_sensor_s=self.t_s,
            front_mm=front_mm,
            rear_mm=rear_mm,
        )
        return pose_pkt, tof_pkt, us_pkt

    def generate_steps(
        self,
        n_steps: int = 120,
        dt_s: float = 1.0 / 15.0,
    ) -> list[tuple[PosePacket, ToFPacket, UltrasonicPacket]]:
        return [self.step(dt_s=dt_s) for _ in range(n_steps)]
