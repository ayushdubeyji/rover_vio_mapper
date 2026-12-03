"""6-DOF coordinate transforms, static extrinsics, NTP clock sync, SLERP ring buffer, and VL53L5CX ray LUT."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import yaml

from contracts.schemas import PosePacket

DEFAULT_MAX_OMEGA_Z_RADPS: float = 0.65
DEFAULT_MAX_POSE_AGE_S: float = 0.12
DEFAULT_POSE_BUFFER_S: float = 5.0
VL53L5CX_FOV_DEG: float = 45.0


def normalize_quat_xyzw(q: np.ndarray | tuple[float, float, float, float]) -> np.ndarray:
    """Normalize an (x, y, z, w) quaternion; returns identity if norm is degenerate."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    arr = arr / norm
    if arr[3] < 0.0:
        arr = -arr
    return arr


def arcore_pos_to_ros(pos_ar: np.ndarray | tuple[float, float, float]) -> np.ndarray:
    """Convert OpenGL/WebXR/ARCore position (x, y, z) to ROS REP-103: (-z, -x, +y)."""
    x_ar, y_ar, z_ar = float(pos_ar[0]), float(pos_ar[1]), float(pos_ar[2])
    return np.array([-z_ar, -x_ar, y_ar], dtype=np.float64)


def arcore_quat_to_ros(quat_ar_xyzw: np.ndarray | tuple[float, float, float, float]) -> np.ndarray:
    """Convert OpenGL/WebXR/ARCore quaternion (xyzw) to ROS REP-103 (-qz, -qx, +qy, qw)."""
    qx, qy, qz, qw = (
        float(quat_ar_xyzw[0]),
        float(quat_ar_xyzw[1]),
        float(quat_ar_xyzw[2]),
        float(quat_ar_xyzw[3]),
    )
    return normalize_quat_xyzw(np.array([-qz, -qx, qy, qw], dtype=np.float64))


def quat_to_rotmat(q_xyzw: np.ndarray | tuple[float, float, float, float]) -> np.ndarray:
    """Convert unit quaternion (x, y, z, w) to 3x3 proper rotation matrix (det = +1)."""
    x, y, z, w = normalize_quat_xyzw(q_xyzw)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 proper rotation matrix to normalized (x, y, z, w) quaternion."""
    m = np.asarray(R, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return normalize_quat_xyzw(np.array([x, y, z, w], dtype=np.float64))


def euler_to_rotmat(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Intrinsic ZYX (ROS RPY) Euler angles to 3x3 rotation matrix: Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def rotmat_to_euler(R: np.ndarray) -> tuple[float, float, float]:
    """3x3 rotation matrix to (roll, pitch, yaw) in radians (intrinsic ZYX)."""
    m = np.asarray(R, dtype=np.float64)
    sy = -float(np.clip(m[2, 0], -1.0, 1.0))
    pitch = math.asin(sy)
    if abs(abs(sy) - 1.0) > 1e-6:
        roll = math.atan2(float(m[2, 1]), float(m[2, 2]))
        yaw = math.atan2(float(m[1, 0]), float(m[0, 0]))
    else:
        roll = math.atan2(-float(m[1, 2]), float(m[1, 1]))
        yaw = 0.0
    return roll, pitch, yaw


def quat_to_euler(q_xyzw: np.ndarray | tuple[float, float, float, float]) -> tuple[float, float, float]:
    """Quaternion (xyzw) to (roll, pitch, yaw) in radians."""
    return rotmat_to_euler(quat_to_rotmat(q_xyzw))


def slerp_quat(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation between unit quaternions (xyzw)."""
    a = normalize_quat_xyzw(q0)
    b = normalize_quat_xyzw(q1)
    t = float(np.clip(alpha, 0.0, 1.0))
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        return normalize_quat_xyzw(a + t * (b - a))
    dot = min(1.0, max(-1.0, dot))
    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    if sin_theta_0 < 1e-9:
        return a
    theta = theta_0 * t
    sin_theta = math.sin(theta)
    s0 = math.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    return normalize_quat_xyzw(s0 * a + s1 * b)


def wrap_angle_pi(angle_rad: float) -> float:
    """Wrap angle in radians to [-pi, +pi)."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class Transform3D:
    """Rigid SE(3) transform represented by translation (m) and rotation matrix."""

    translation: np.ndarray
    rotation: np.ndarray

    @classmethod
    def identity(cls) -> "Transform3D":
        return cls(
            translation=np.zeros(3, dtype=np.float64),
            rotation=np.eye(3, dtype=np.float64),
        )

    @classmethod
    def from_xyz_rpy(
        cls,
        x_m: float = 0.0,
        y_m: float = 0.0,
        z_m: float = 0.0,
        roll_rad: float = 0.0,
        pitch_rad: float = 0.0,
        yaw_rad: float = 0.0,
    ) -> "Transform3D":
        return cls(
            translation=np.array([x_m, y_m, z_m], dtype=np.float64),
            rotation=euler_to_rotmat(roll_rad, pitch_rad, yaw_rad),
        )

    @classmethod
    def from_pos_quat(
        cls,
        position: np.ndarray | tuple[float, float, float],
        quat_xyzw: np.ndarray | tuple[float, float, float, float],
    ) -> "Transform3D":
        return cls(
            translation=np.asarray(position, dtype=np.float64).reshape(3),
            rotation=quat_to_rotmat(quat_xyzw),
        )

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "Transform3D":
        return cls.from_xyz_rpy(
            x_m=float(cfg.get("x_m", 0.0)),
            y_m=float(cfg.get("y_m", 0.0)),
            z_m=float(cfg.get("z_m", 0.0)),
            roll_rad=float(cfg.get("roll_rad", 0.0)),
            pitch_rad=float(cfg.get("pitch_rad", 0.0)),
            yaw_rad=float(cfg.get("yaw_rad", 0.0)),
        )

    def to_matrix(self) -> np.ndarray:
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = self.rotation
        mat[:3, 3] = self.translation
        return mat

    def inverse(self) -> "Transform3D":
        r_inv = self.rotation.T
        t_inv = -(r_inv @ self.translation)
        return Transform3D(translation=t_inv, rotation=r_inv)

    def compose(self, other: "Transform3D") -> "Transform3D":
        return Transform3D(
            translation=self.translation + (self.rotation @ other.translation),
            rotation=self.rotation @ other.rotation,
        )

    def __matmul__(self, other: "Transform3D") -> "Transform3D":
        return self.compose(other)

    def transform_points(self, pts: np.ndarray) -> np.ndarray:
        """Transform (N, 3) points from child frame into parent frame."""
        arr = np.asarray(pts, dtype=np.float64)
        return (arr @ self.rotation.T) + self.translation

    def quat_xyzw(self) -> np.ndarray:
        return rotmat_to_quat(self.rotation)

    def euler_rpy(self) -> tuple[float, float, float]:
        return rotmat_to_euler(self.rotation)


class ClockSyncEstimator:
    """NTP-style RTT and clock offset estimator between phone client (ms) and server (ms/s)."""

    def __init__(self, window_size: int = 16) -> None:
        self._samples: deque[tuple[float, float]] = deque(maxlen=max(1, window_size))
        self.last_rtt_ms: float = 0.0
        self.last_offset_ms: float = 0.0

    def update(self, t0: float, t1: float, t2: float, t3: float) -> tuple[float, float]:
        """Update with NTP timestamps (same unit, e.g. ms); returns (offset, rtt)."""
        rtt = (float(t3) - float(t0)) - (float(t2) - float(t1))
        offset = ((float(t1) - float(t0)) + (float(t2) - float(t3))) * 0.5
        self.last_rtt_ms = max(0.0, rtt)
        self.last_offset_ms = offset
        self._samples.append((self.last_rtt_ms, offset))
        return self.offset_ms, self.rtt_ms

    def update_from_arrival(self, t_client_ms: float, t_server_s: float) -> None:
        """Fallback coarse sync when no explicit NTP handshake has completed yet."""
        if not self._samples:
            self.last_offset_ms = float(t_server_s) * 1000.0 - float(t_client_ms)

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    @property
    def offset_ms(self) -> float:
        """Estimated (t_server_ms - t_client_ms), favoring lowest-RTT samples."""
        if not self._samples:
            return self.last_offset_ms
        min_rtt = min(r for r, _ in self._samples)
        cutoff = min_rtt * 1.5 + 1.0
        best = [off for r, off in self._samples if r <= cutoff]
        return float(sum(best) / len(best)) if best else self.last_offset_ms

    @property
    def offset_s(self) -> float:
        return self.offset_ms * 0.001

    @property
    def rtt_ms(self) -> float:
        if not self._samples:
            return self.last_rtt_ms
        return float(min(r for r, _ in self._samples))

    def client_ms_to_server_s(self, t_client_ms: float) -> float:
        return (float(t_client_ms) + self.offset_ms) * 0.001


@dataclass(frozen=True)
class PoseSample:
    t_s: float
    position: np.ndarray
    quat_xyzw: np.ndarray
    tracking_state: str
    omega_z_radps: float


@dataclass(frozen=True)
class InterpolatedPose:
    ok: bool
    reason: Literal["ok", "empty", "age", "tracking", "blur"]
    t_s: float
    position: np.ndarray
    quat_xyzw: np.ndarray
    omega_z_radps: float
    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    transform: Transform3D


class PoseRingBuffer:
    """5-second time-indexed 6-DOF pose buffer with linear position + quaternion SLERP."""

    def __init__(
        self,
        window_s: float = DEFAULT_POSE_BUFFER_S,
        max_pose_age_s: float = DEFAULT_MAX_POSE_AGE_S,
        max_omega_z_radps: float = DEFAULT_MAX_OMEGA_Z_RADPS,
    ) -> None:
        self.window_s = float(window_s)
        self.max_pose_age_s = float(max_pose_age_s)
        self.max_omega_z_radps = float(max_omega_z_radps)
        self._samples: list[PoseSample] = []

    def clear(self) -> None:
        self._samples.clear()

    def replace_latest(
        self,
        t_s: float,
        position: np.ndarray,
        quat_xyzw: np.ndarray,
        tracking_state: str,
        omega_z_radps: float = 0.0,
    ) -> PoseSample:
        """Reset buffer to a single aligned sample (used on zero_home to prevent frame mixing)."""
        self._samples.clear()
        return self.push(
            t_s=t_s,
            position=position,
            quat_xyzw=quat_xyzw,
            tracking_state=tracking_state,
            omega_z_radps=omega_z_radps,
        )

    def __len__(self) -> int:
        return len(self._samples)

    def latest(self) -> Optional[PoseSample]:
        return self._samples[-1] if self._samples else None

    def push(
        self,
        t_s: float,
        position: np.ndarray | tuple[float, float, float],
        quat_xyzw: np.ndarray | tuple[float, float, float, float],
        tracking_state: str = "tracking",
        omega_z_radps: Optional[float] = None,
    ) -> PoseSample:
        t_val = float(t_s)
        pos = np.asarray(position, dtype=np.float64).reshape(3)
        quat = normalize_quat_xyzw(quat_xyzw)

        if omega_z_radps is None:
            omega_z = 0.0
            if self._samples:
                prev = self._samples[-1]
                dt = t_val - prev.t_s
                if dt > 1e-4:
                    _, _, yaw_prev = quat_to_euler(prev.quat_xyzw)
                    _, _, yaw_cur = quat_to_euler(quat)
                    omega_z = wrap_angle_pi(yaw_cur - yaw_prev) / dt
        else:
            omega_z = float(omega_z_radps)

        sample = PoseSample(
            t_s=t_val,
            position=pos,
            quat_xyzw=quat,
            tracking_state=tracking_state,
            omega_z_radps=omega_z,
        )

        if not self._samples or t_val >= self._samples[-1].t_s:
            self._samples.append(sample)
        else:
            idx = 0
            while idx < len(self._samples) and self._samples[idx].t_s <= t_val:
                idx += 1
            self._samples.insert(idx, sample)

        cutoff = self._samples[-1].t_s - self.window_s
        while len(self._samples) > 1 and self._samples[0].t_s < cutoff:
            self._samples.pop(0)
        return sample

    def _reject(self, reason: Literal["empty", "age", "tracking", "blur"], t_s: float, omega_z: float = 0.0) -> InterpolatedPose:
        ident = Transform3D.identity()
        return InterpolatedPose(
            ok=False,
            reason=reason,
            t_s=t_s,
            position=np.zeros(3, dtype=np.float64),
            quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            omega_z_radps=omega_z,
            roll_rad=0.0,
            pitch_rad=0.0,
            yaw_rad=0.0,
            transform=ident,
        )

    def interpolate(self, t_tof_s: float) -> InterpolatedPose:
        """Interpolate pose at exact t_tof_s via linear position + SLERP quaternion."""
        t_q = float(t_tof_s)
        if not self._samples:
            return self._reject("empty", t_q)

        # Locate bracketing samples
        if t_q <= self._samples[0].t_s:
            s0 = s1 = self._samples[0]
            nearest_dt = abs(t_q - s0.t_s)
            alpha = 0.0
        elif t_q >= self._samples[-1].t_s:
            s0 = s1 = self._samples[-1]
            nearest_dt = abs(t_q - s0.t_s)
            alpha = 0.0
        else:
            hi = 1
            while hi < len(self._samples) and self._samples[hi].t_s < t_q:
                hi += 1
            s0 = self._samples[hi - 1]
            s1 = self._samples[hi]
            span = s1.t_s - s0.t_s
            alpha = (t_q - s0.t_s) / span if span > 1e-9 else 0.0
            nearest_dt = min(abs(t_q - s0.t_s), abs(s1.t_s - t_q))

        if nearest_dt > self.max_pose_age_s:
            return self._reject("age", t_q)

        if s0.tracking_state != "tracking" or s1.tracking_state != "tracking":
            return self._reject("tracking", t_q)

        omega_interp = (1.0 - alpha) * s0.omega_z_radps + alpha * s1.omega_z_radps
        if max(abs(s0.omega_z_radps), abs(s1.omega_z_radps), abs(omega_interp)) > self.max_omega_z_radps:
            return self._reject("blur", t_q, omega_z=omega_interp)

        pos = (1.0 - alpha) * s0.position + alpha * s1.position
        quat = slerp_quat(s0.quat_xyzw, s1.quat_xyzw, alpha)
        tf = Transform3D.from_pos_quat(pos, quat)
        roll, pitch, yaw = tf.euler_rpy()
        return InterpolatedPose(
            ok=True,
            reason="ok",
            t_s=t_q,
            position=pos,
            quat_xyzw=quat,
            omega_z_radps=omega_interp,
            roll_rad=roll,
            pitch_rad=pitch,
            yaw_rad=yaw,
            transform=tf,
        )


def build_vl53l5cx_ray_lut(grid_dim: int = 8, fov_deg: float = VL53L5CX_FOV_DEG) -> np.ndarray:
    """Build row-major unit ray LUT of shape (grid_dim * grid_dim, 3) in ROS ToF frame (+X fwd, +Y left, +Z up).

    For grid_dim=8 and fov_deg=45.0, zone centers are at:
    +/-2.8125 deg, +/-8.4375 deg, +/-14.0625 deg, +/-19.6875 deg.
    For grid_dim=4 fallback, zone centers are +/-5.625 deg, +/-16.875 deg.
    """
    if grid_dim not in (4, 8):
        raise ValueError(f"VL53L5CX grid_dim must be 4 or 8, got {grid_dim}")
    step_rad = math.radians(fov_deg) / float(grid_dim)
    half_idx = 0.5 * float(grid_dim - 1)
    rays = np.empty((grid_dim * grid_dim, 3), dtype=np.float64)
    idx = 0
    for r in range(grid_dim):
        elev = (half_idx - float(r)) * step_rad
        tz = math.tan(elev)
        for c in range(grid_dim):
            azim = (half_idx - float(c)) * step_rad
            ty = math.tan(azim)
            inv_norm = 1.0 / math.sqrt(1.0 + ty * ty + tz * tz)
            rays[idx, 0] = inv_norm
            rays[idx, 1] = ty * inv_norm
            rays[idx, 2] = tz * inv_norm
            idx += 1
    return rays


VL53L5CX_RAY_LUT_8X8: np.ndarray = build_vl53l5cx_ray_lut(8, VL53L5CX_FOV_DEG)
VL53L5CX_RAY_LUT_4X4: np.ndarray = build_vl53l5cx_ray_lut(4, VL53L5CX_FOV_DEG)


def get_vl53l5cx_ray_lut(resolution: int = 64) -> np.ndarray:
    """Return cached unit rays for 64 (8x8) or 16 (4x4) VL53L5CX resolution."""
    if resolution == 64:
        return VL53L5CX_RAY_LUT_8X8
    if resolution == 16:
        return VL53L5CX_RAY_LUT_4X4
    raise ValueError(f"Unsupported VL53L5CX resolution {resolution}; expected 64 or 16.")


class PoseTransformManager:
    """Manages phone->ROS conversion, extrinsics (T_base_phone, T_base_tof), Zero Home Pose, and 5s SLERP buffer."""

    def __init__(
        self,
        t_base_phone: Optional[Transform3D] = None,
        t_base_tof: Optional[Transform3D] = None,
        window_s: float = DEFAULT_POSE_BUFFER_S,
        max_pose_age_s: float = DEFAULT_MAX_POSE_AGE_S,
        max_omega_z_radps: float = DEFAULT_MAX_OMEGA_Z_RADPS,
        phone_mount_preset: str = "flat_screen_up",
    ) -> None:
        self.t_base_phone = t_base_phone or Transform3D.from_xyz_rpy(0.0, 0.0, 0.18, 0.0, 0.0, 0.0)
        self.t_base_tof = t_base_tof or Transform3D.from_xyz_rpy(0.090, 0.0, 0.155, 0.0, 0.0, 0.0)
        self.phone_mount_preset = phone_mount_preset
        self.clock_sync = ClockSyncEstimator()
        self.buffer = PoseRingBuffer(
            window_s=window_s,
            max_pose_age_s=max_pose_age_s,
            max_omega_z_radps=max_omega_z_radps,
        )
        self._latest_raw_base: Optional[Transform3D] = None
        self._r_tilt_inv: np.ndarray = np.eye(3, dtype=np.float64)
        self._r_yaw_align: np.ndarray = np.eye(3, dtype=np.float64)
        self._p_raw_base_0: np.ndarray = np.zeros(3, dtype=np.float64)
        self._origin_xy: np.ndarray = np.zeros(2, dtype=np.float64)
        self._home_active: bool = False
        self._pending_home: Optional[tuple[float, float]] = None

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path,
        rover_profile: Literal["2wd", "mecanum"] = "2wd",
    ) -> "PoseTransformManager":
        with open(yaml_path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        mapping_cfg = cfg.get("mapping", {})
        rover_cfg = cfg["rovers"][rover_profile]
        t_bp = Transform3D.from_dict(rover_cfg["t_base_phone"])
        t_bt = Transform3D.from_dict(rover_cfg["t_base_tof"])
        preset = str(rover_cfg["t_base_phone"].get("preset", "flat_screen_up"))
        return cls(
            t_base_phone=t_bp,
            t_base_tof=t_bt,
            window_s=float(mapping_cfg.get("pose_buffer_s", DEFAULT_POSE_BUFFER_S)),
            max_pose_age_s=float(mapping_cfg.get("max_pose_age_s", DEFAULT_MAX_POSE_AGE_S)),
            max_omega_z_radps=float(mapping_cfg.get("max_omega_z_radps", DEFAULT_MAX_OMEGA_Z_RADPS)),
            phone_mount_preset=preset,
        )

    def set_phone_mount_preset(self, preset_name: str, preset_cfg: dict[str, Any]) -> None:
        self.phone_mount_preset = preset_name
        self.t_base_phone = Transform3D.from_dict(preset_cfg)

    def _raw_phone_to_raw_base(self, t_raw_phone: Transform3D) -> Transform3D:
        return t_raw_phone @ self.t_base_phone.inverse()

    def _apply_home_transform(self, t_raw_base: Transform3D) -> Transform3D:
        if not self._home_active:
            return t_raw_base
        r_leveled = t_raw_base.rotation @ self._r_tilt_inv
        r_world = self._r_yaw_align @ r_leveled
        p_world = self._r_yaw_align @ (t_raw_base.translation - self._p_raw_base_0)
        p_world[0] += self._origin_xy[0]
        p_world[1] += self._origin_xy[1]
        return Transform3D(translation=p_world, rotation=r_world)

    def zero_home(self, origin_x: float = 0.0, origin_y: float = 0.0) -> bool:
        """Level pitch/roll and align current rover (x, y, yaw) to (origin_x, origin_y, 0.0)."""
        if self._latest_raw_base is None:
            self._pending_home = (float(origin_x), float(origin_y))
            return False

        raw_base = self._latest_raw_base
        roll0, pitch0, yaw0 = raw_base.euler_rpy()
        r_tilt0 = euler_to_rotmat(roll0, pitch0, 0.0)
        self._r_tilt_inv = r_tilt0.T
        self._r_yaw_align = euler_to_rotmat(0.0, 0.0, -yaw0)
        self._p_raw_base_0 = raw_base.translation.copy()
        self._origin_xy = np.array([float(origin_x), float(origin_y)], dtype=np.float64)
        self._home_active = True
        self._pending_home = None

        # Replace buffer with aligned current pose so frame origin/leveling is consistent
        latest = self.buffer.latest()
        if latest is not None:
            aligned = self._apply_home_transform(raw_base)
            self.buffer.replace_latest(
                t_s=latest.t_s,
                position=aligned.translation,
                quat_xyzw=aligned.quat_xyzw(),
                tracking_state=latest.tracking_state,
                omega_z_radps=0.0,
            )
        return True

    def reset_home(self) -> None:
        self._home_active = False
        self._pending_home = None
        self._r_tilt_inv = np.eye(3, dtype=np.float64)
        self._r_yaw_align = np.eye(3, dtype=np.float64)
        self._p_raw_base_0 = np.zeros(3, dtype=np.float64)
        self._origin_xy = np.zeros(2, dtype=np.float64)

    def ingest_pose_packet(self, pkt: PosePacket, server_rx_s: Optional[float] = None) -> PoseSample:
        """Convert PosePacket (arcore_opengl or ros_rep103), apply extrinsics + home, and store in ring buffer."""
        if pkt.t_server_s is not None:
            t_s = float(pkt.t_server_s)
            self.clock_sync.update_from_arrival(pkt.t_client_ms, t_s)
        elif self.clock_sync.sample_count > 0:
            t_s = self.clock_sync.client_ms_to_server_s(pkt.t_client_ms)
        elif server_rx_s is not None:
            t_s = float(server_rx_s)
            self.clock_sync.update_from_arrival(pkt.t_client_ms, t_s)
        else:
            t_s = float(pkt.t_client_ms) * 0.001

        raw_pos = (pkt.position.x, pkt.position.y, pkt.position.z)
        raw_quat = (pkt.orientation.x, pkt.orientation.y, pkt.orientation.z, pkt.orientation.w)
        if pkt.frame == "arcore_opengl":
            pos_ros = arcore_pos_to_ros(raw_pos)
            quat_ros = arcore_quat_to_ros(raw_quat)
            t_raw_phone = Transform3D.from_pos_quat(pos_ros, quat_ros)
            t_raw_base = self._raw_phone_to_raw_base(t_raw_phone)
        elif pkt.frame == "base_link":
            pos_ros = np.asarray(raw_pos, dtype=np.float64)
            quat_ros = normalize_quat_xyzw(raw_quat)
            t_raw_base = Transform3D.from_pos_quat(pos_ros, quat_ros)
        else:
            pos_ros = np.asarray(raw_pos, dtype=np.float64)
            quat_ros = normalize_quat_xyzw(raw_quat)
            t_raw_phone = Transform3D.from_pos_quat(pos_ros, quat_ros)
            t_raw_base = self._raw_phone_to_raw_base(t_raw_phone)
        self._latest_raw_base = t_raw_base

        if self._pending_home is not None and pkt.tracking_state == "tracking":
            ox, oy = self._pending_home
            self._pending_home = None
            roll0, pitch0, yaw0 = t_raw_base.euler_rpy()
            self._r_tilt_inv = euler_to_rotmat(roll0, pitch0, 0.0).T
            self._r_yaw_align = euler_to_rotmat(0.0, 0.0, -yaw0)
            self._p_raw_base_0 = t_raw_base.translation.copy()
            self._origin_xy = np.array([ox, oy], dtype=np.float64)
            self._home_active = True

        t_world_base = self._apply_home_transform(t_raw_base)
        return self.buffer.push(
            t_s=t_s,
            position=t_world_base.translation,
            quat_xyzw=t_world_base.quat_xyzw(),
            tracking_state=pkt.tracking_state,
            omega_z_radps=pkt.omega_z_radps,
        )

    def get_base_pose(self, t_tof_s: float) -> InterpolatedPose:
        """Interpolate rover base pose in ROS world frame at exact ToF timestamp."""
        return self.buffer.interpolate(t_tof_s)

    def get_tof_pose(self, t_tof_s: float) -> tuple[InterpolatedPose, Transform3D]:
        """Interpolate rover base pose and return (InterpolatedPose, T_world_tof)."""
        base_pose = self.buffer.interpolate(t_tof_s)
        if not base_pose.ok:
            return base_pose, Transform3D.identity()
        return base_pose, base_pose.transform @ self.t_base_tof
