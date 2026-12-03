"""Frozen Phase 0 Pydantic v2 Interface Contracts for Smartphone ARCore VIO + VL53L5CX 8x8 ToF Mapper.

IMMUTABLE ENGINEERING CONSTRAINTS:
- Default map resolution is strictly 0.02 m/px (2 cm/px). Resolutions < 0.01 m/px are rejected.
- OpenGL/WebXR/ARCore -> ROS REP-103:
    pos:  x_ros = -z_ar, y_ros = -x_ar, z_ros = +y_ar
    quat: q_ros = (-qz_ar, -qx_ar, +qy_ar, qw_ar)  (xyzw order, proper rotation det = +1)
- VL53L5CX 8x8 ToF validity: target_status in (5, 9) AND 0.08 <= dist_m <= 3.50.
- 2D occupancy grid Z-clip: 0.05 <= z_world <= 0.45 m.
- Nav2 PGM export: row 0 = y_max (Y-flipped), free=254, occ=0, unknown=205.
"""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_MAP_RESOLUTION_M: float = 0.02
MIN_MAP_RESOLUTION_M: float = 0.01
MAX_MAP_RESOLUTION_M: float = 0.25


def validate_map_resolution(value: float) -> float:
    """Reject resolutions < 0.01 m/px (e.g. 0.005 m/px wastes CPU and mismatches 8x8 ToF)."""
    v = float(value)
    if v < MIN_MAP_RESOLUTION_M:
        raise ValueError(
            f"Map resolution {v:.4f} m/px is below minimum {MIN_MAP_RESOLUTION_M:.2f} m/px "
            f"(default {DEFAULT_MAP_RESOLUTION_M:.2f} m/px required for 8x8 ToF + Nav2)."
        )
    if v > MAX_MAP_RESOLUTION_M:
        raise ValueError(f"Map resolution {v:.4f} m/px exceeds maximum {MAX_MAP_RESOLUTION_M:.2f} m/px.")
    return v


class Vec3(BaseModel):
    model_config = ConfigDict(extra="ignore")
    x: float
    y: float
    z: float


class QuatXYZW(BaseModel):
    """Quaternion in (x, y, z, w) order."""
    model_config = ConfigDict(extra="ignore")
    x: float
    y: float
    z: float
    w: float


class WebXRDepthFrame(BaseModel):
    """Optional sparse 2 Hz WebXR depth-sensing payload (never required for ARCore tracking)."""
    model_config = ConfigDict(extra="ignore")
    type: Literal["depth"] = "depth"
    t_client_ms: float
    width: int = Field(gt=0, le=640)
    height: int = Field(gt=0, le=480)
    raw_value_to_meters: float = Field(gt=0.0)
    depth_m: list[float]


class PosePacket(BaseModel):
    """Phone WebXR/ARCore or onboard EKF/SLAM 6-DOF pose frame."""
    model_config = ConfigDict(extra="ignore")
    type: Literal["pose"] = "pose"
    seq: int = Field(ge=0)
    t_client_ms: float
    t_server_s: Optional[float] = None
    tracking_state: Literal["tracking", "limited", "lost", "initializing"] = "tracking"
    frame: Literal["arcore_opengl", "ros_rep103", "base_link"] = "arcore_opengl"
    pose_source: Literal["arcore", "onboard_slam"] = "arcore"
    position: Vec3
    orientation: QuatXYZW
    omega_z_radps: Optional[float] = None
    battery_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    depth_supported: bool = False
    screen_angle_deg: Optional[int] = None
    mount_preset: Optional[str] = None


class OnboardPoseHint(BaseModel):
    """Optional synchronized onboard EKF/SLAM + IMU pose bundled with ToFPacket for camera-free mapping."""
    model_config = ConfigDict(extra="ignore")
    x_m: float = 0.0
    y_m: float = 0.0
    z_m: float = 0.0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_rad: float = 0.0
    omega_z_radps: float = 0.0


class PhonePresetRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    preset: str = Field(min_length=1, max_length=64)


class ToFPacket(BaseModel):
    """VL53L5CX 8x8 ToF matrix packet (64 zones, row-major) sent over /ws/tof or UDP/Serial."""
    model_config = ConfigDict(extra="ignore")
    type: Literal["tof"] = "tof"
    seq: int = Field(ge=0)
    t_sensor_s: float
    rover_profile: Literal["2wd", "mecanum"] = "2wd"
    resolution: Literal[16, 64] = 64
    distances_mm: list[float] = Field(min_length=16, max_length=64)
    target_status: list[int] = Field(min_length=16, max_length=64)
    front_us_mm: Optional[float] = None
    rear_us_mm: Optional[float] = None
    onboard_pose: Optional[OnboardPoseHint] = None

    @model_validator(mode="after")
    def _validate_lengths(self) -> "ToFPacket":
        if len(self.distances_mm) != self.resolution or len(self.target_status) != self.resolution:
            raise ValueError(
                f"Expected {self.resolution} distances_mm and target_status entries, "
                f"got {len(self.distances_mm)} and {len(self.target_status)}"
            )
        return self


class UltrasonicPacket(BaseModel):
    """Dual front (0 deg) + rear (180 deg) ultrasonic packet at 5-10 cm mount height."""
    model_config = ConfigDict(extra="ignore")
    type: Literal["ultrasonic"] = "ultrasonic"
    seq: int = Field(ge=0)
    t_sensor_s: float
    front_mm: Optional[float] = Field(default=None, ge=0.0)
    rear_mm: Optional[float] = Field(default=None, ge=0.0)


class ClockSyncRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["clock_sync"] = "clock_sync"
    t0_client_ms: float


class ClockSyncResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["clock_sync_ack"] = "clock_sync_ack"
    t0_client_ms: float
    t1_server_ms: float
    t2_server_ms: float


class ZeroHomeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["zero_home"] = "zero_home"
    origin_x_m: float = 0.0
    origin_y_m: float = 0.0


class VirtualWallStroke(BaseModel):
    """Virtual wall or eraser stroke drawn on the dashboard canvas in world meters."""
    model_config = ConfigDict(extra="ignore")
    type: Literal["virtual_wall"] = "virtual_wall"
    action: Literal["draw", "erase", "clear"] = "draw"
    x0_m: float = 0.0
    y0_m: float = 0.0
    x1_m: float = 0.0
    y1_m: float = 0.0
    width_m: float = Field(default=0.06, ge=0.02, le=0.50)


class MapExportRequest(BaseModel):
    """Export request for Nav2 .pgm + .yaml + 3D .ply + rover costmap overlays."""
    model_config = ConfigDict(extra="ignore")
    type: Literal["export_map"] = "export_map"
    map_name: str = Field(default="room_map", min_length=1, max_length=64)
    resolution: float = Field(default=DEFAULT_MAP_RESOLUTION_M)
    include_virtual_walls: bool = True
    export_ply: bool = True
    rover_profile: Literal["2wd", "mecanum", "both"] = "both"

    @field_validator("resolution")
    @classmethod
    def _check_resolution(cls, value: float) -> float:
        return validate_map_resolution(value)


class MapExportResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    ok: bool
    map_name: str
    resolution: float = DEFAULT_MAP_RESOLUTION_M
    pgm_path: str
    yaml_path: str
    ply_path: Optional[str] = None
    overlay_2wd_path: Optional[str] = None
    overlay_mecanum_path: Optional[str] = None
    width_px: int
    height_px: int
    origin: list[float]
    occupied_cells: int
    free_cells: int
    unknown_cells: int
    point_count_3d: int


class DashboardStatusFrame(BaseModel):
    """Server -> /ws/ui live status snapshot."""
    model_config = ConfigDict(extra="ignore")
    type: Literal["state"] = "state"
    t_server_s: float
    rover_profile: Literal["2wd", "mecanum"] = "2wd"
    resolution: float = DEFAULT_MAP_RESOLUTION_M
    arcore_connected: bool = False
    arcore_tracking_state: str = "disconnected"
    arcore_hz: float = 0.0
    arcore_clock_offset_ms: float = 0.0
    pose_source: str = "none"
    onboard_pose_connected: bool = False
    onboard_pose_hz: float = 0.0
    phone_mount_preset: str = "landscape_upright_forward"
    screen_angle_deg: Optional[int] = None
    tof_connected: bool = False
    tof_hz: float = 0.0
    tof_accepted_frames: int = 0
    tof_rejected_blur: int = 0
    tof_rejected_age: int = 0
    tof_rejected_tracking: int = 0
    pose_x_m: float = 0.0
    pose_y_m: float = 0.0
    pose_z_m: float = 0.0
    pose_roll_deg: float = 0.0
    pose_pitch_deg: float = 0.0
    pose_yaw_deg: float = 0.0
    omega_z_radps: float = 0.0
    front_us_mm: Optional[float] = None
    rear_us_mm: Optional[float] = None
    tof_grid_mm: list[float] = Field(default_factory=list)
    tof_status: list[int] = Field(default_factory=list)
    trajectory: list[list[float]] = Field(default_factory=list)
    point_count_3d: int = 0
    virtual_wall_count: int = 0
    map_width_px: int = 0
    map_height_px: int = 0
    map_origin_x_m: float = -4.0
    map_origin_y_m: float = -4.0
    map_stats: dict[str, int] = Field(default_factory=dict)
