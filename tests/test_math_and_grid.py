"""Pytest suite verifying all immutable math, sensor fusion, grid, and Nav2 export constraints."""

from __future__ import annotations

import math
from pathlib import Path
import struct
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from pydantic import ValidationError
import pytest
import yaml

from contracts.schemas import (
    DEFAULT_MAP_RESOLUTION_M,
    MapExportRequest,
    PosePacket,
    QuatXYZW,
    ToFPacket,
    UltrasonicPacket,
    Vec3,
    VirtualWallStroke,
    validate_map_resolution,
)
from mapper.exporter import (
    MapExporter,
    build_2wd_costmap_overlay,
    build_mecanum_costmap_overlay,
)
from mapper.grid_engine import OccupancyGridEngine, bresenham_line
from mapper.tof_ingestors import (
    AUX_SENS_US_FRONT,
    AUX_SENS_US_REAR,
    AUX_STRUCT,
    PKT_ROVER_TO_PC_AUX,
    PKT_ROVER_TO_PC_TELEM,
    ROVER2WD_SOF0,
    ROVER2WD_SOF1,
    STATUS_TOF_OK,
    TELEM_STRUCT,
    SerialStreamParser,
    SyntheticRoomSimulator,
    crc16_ccitt,
    decode_rover_aux_16b,
    decode_rover_telemetry_222b,
)
from mapper.transforms import (
    ClockSyncEstimator,
    PoseRingBuffer,
    PoseTransformManager,
    Transform3D,
    arcore_pos_to_ros,
    arcore_quat_to_ros,
    build_vl53l5cx_ray_lut,
    euler_to_rotmat,
    get_vl53l5cx_ray_lut,
    quat_to_euler,
    quat_to_rotmat,
    rotmat_to_euler,
    rotmat_to_quat,
)

CONFIG_PATH = REPO_ROOT / "config" / "rover_profiles.yaml"


def _parse_pgm_p5(pgm_path: Path) -> tuple[int, int, int, np.ndarray]:
    data = pgm_path.read_bytes()
    header_end = 0
    tokens: list[bytes] = []
    i = 0
    n = len(data)
    while i < n and len(tokens) < 4:
        b = data[i : i + 1]
        if b == b"#":
            nl = data.find(b"\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if b in (b" ", b"\t", b"\r", b"\n"):
            i += 1
            continue
        j = i
        while j < n and data[j : j + 1] not in (b" ", b"\t", b"\r", b"\n", b"#"):
            j += 1
        tokens.append(data[i:j])
        i = j
        if len(tokens) == 4:
            header_end = j + 1
            break
    assert tokens[0] == b"P5"
    w, h, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    pixels = np.frombuffer(data[header_end:], dtype=np.uint8)
    assert pixels.size == w * h
    return w, h, maxval, pixels.reshape((h, w))


def _make_pose_pkt(
    seq: int,
    t_s: float,
    x_ros: float = 0.0,
    y_ros: float = 0.0,
    z_ros: float = 0.18,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    tracking_state: str = "tracking",
    omega_z: float = 0.0,
    frame: str = "ros_rep103",
) -> PosePacket:
    R = euler_to_rotmat(roll, pitch, yaw)
    q = rotmat_to_quat(R)
    if frame == "arcore_opengl":
        pos = Vec3(x=-y_ros, y=z_ros, z=-x_ros)
        quat = QuatXYZW(x=-q[1], y=q[2], z=-q[0], w=q[3])
    else:
        pos = Vec3(x=x_ros, y=y_ros, z=z_ros)
        quat = QuatXYZW(x=q[0], y=q[1], z=q[2], w=q[3])
    return PosePacket(
        seq=seq,
        t_client_ms=t_s * 1000.0,
        t_server_s=t_s,
        tracking_state=tracking_state,  # type: ignore[arg-type]
        frame=frame,  # type: ignore[arg-type]
        position=pos,
        orientation=quat,
        omega_z_radps=omega_z,
    )


def test_resolution_defaults_and_rejection() -> None:
    assert DEFAULT_MAP_RESOLUTION_M == pytest.approx(0.02)
    req_default = MapExportRequest()
    assert req_default.resolution == pytest.approx(0.02)

    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    assert cfg["mapping"]["resolution"] == pytest.approx(0.02)
    assert cfg["mapping"]["min_resolution"] == pytest.approx(0.01)

    engine = OccupancyGridEngine.from_yaml(CONFIG_PATH, rover_profile="2wd")
    assert engine.resolution == pytest.approx(0.02)

    with pytest.raises(ValueError):
        validate_map_resolution(0.005)
    with pytest.raises(ValueError):
        validate_map_resolution(0.0099)
    with pytest.raises(ValidationError):
        MapExportRequest(resolution=0.005)
    with pytest.raises(ValueError):
        OccupancyGridEngine(resolution=0.005)

    assert validate_map_resolution(0.01) == pytest.approx(0.01)
    assert validate_map_resolution(0.02) == pytest.approx(0.02)


def test_arcore_to_ros_rep103_position_and_quaternion() -> None:
    pos_ar = (0.35, 0.18, -1.25)
    pos_ros = arcore_pos_to_ros(pos_ar)
    np.testing.assert_allclose(pos_ros, np.array([1.25, -0.35, 0.18]), atol=1e-12)

    # Yaw +90 deg around ARCore +Y_up -> +90 deg around ROS +Z_up (forward +X_ros -> left +Y_ros)
    th = math.pi / 2.0
    q_ar_yaw = (0.0, math.sin(th / 2.0), 0.0, math.cos(th / 2.0))
    q_ros_yaw = arcore_quat_to_ros(q_ar_yaw)
    np.testing.assert_allclose(q_ros_yaw, np.array([0.0, 0.0, math.sin(th / 2.0), math.cos(th / 2.0)]), atol=1e-12)
    R_yaw = quat_to_rotmat(q_ros_yaw)
    assert np.linalg.det(R_yaw) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(R_yaw.T @ R_yaw, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(R_yaw @ np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), atol=1e-12)

    # Pitch +30 deg around ARCore +X_right tilts -Z_fwd toward +Y_up -> ROS pitch -30 deg (nose up)
    p = math.radians(30.0)
    q_ar_pitch = (math.sin(p / 2.0), 0.0, 0.0, math.cos(p / 2.0))
    q_ros_pitch = arcore_quat_to_ros(q_ar_pitch)
    np.testing.assert_allclose(q_ros_pitch, np.array([0.0, -math.sin(p / 2.0), 0.0, math.cos(p / 2.0)]), atol=1e-12)
    R_pitch = quat_to_rotmat(q_ros_pitch)
    assert np.linalg.det(R_pitch) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(
        R_pitch @ np.array([1.0, 0.0, 0.0]),
        np.array([math.cos(p), 0.0, math.sin(p)]),
        atol=1e-12,
    )

    # Roll +25 deg around ARCore +Z_back -> ROS roll -25 deg around +X_fwd (-Z_ar)
    r = math.radians(25.0)
    q_ar_roll = (0.0, 0.0, math.sin(r / 2.0), math.cos(r / 2.0))
    q_ros_roll = arcore_quat_to_ros(q_ar_roll)
    np.testing.assert_allclose(q_ros_roll, np.array([-math.sin(r / 2.0), 0.0, 0.0, math.cos(r / 2.0)]), atol=1e-12)
    R_roll = quat_to_rotmat(q_ros_roll)
    assert np.linalg.det(R_roll) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(
        R_roll @ np.array([0.0, 1.0, 0.0]),
        np.array([0.0, math.cos(-r), math.sin(-r)]),
        atol=1e-12,
    )

    # Combined arbitrary rotation: verify exact conjugation C_ros_ar @ R_ar @ C_ros_ar.T == R_ros
    C = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    q_ar_comb = np.array([0.12, -0.34, 0.27, 0.892], dtype=np.float64)
    q_ar_comb /= np.linalg.norm(q_ar_comb)
    R_ar = quat_to_rotmat(q_ar_comb)
    R_ros = quat_to_rotmat(arcore_quat_to_ros(q_ar_comb))
    assert np.linalg.det(R_ros) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(R_ros.T @ R_ros, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(R_ros, C @ R_ar @ C.T, atol=1e-12)


def test_zero_home_levels_tilt_and_aligns_origin() -> None:
    mgr = PoseTransformManager.from_yaml(CONFIG_PATH, rover_profile="2wd")
    # Phone tilted (roll=5 deg, pitch=-8 deg, yaw=40 deg) and offset in ARCore world
    roll0 = math.radians(5.0)
    pitch0 = math.radians(-8.0)
    yaw0 = math.radians(40.0)
    t_base_0 = Transform3D.from_xyz_rpy(2.5, -1.3, 0.4, roll0, pitch0, yaw0)
    t_phone_0 = t_base_0 @ mgr.t_base_phone
    p_ros = t_phone_0.translation
    q_ros = rotmat_to_quat(t_phone_0.rotation)

    pkt0 = PosePacket(
        seq=1,
        t_client_ms=1000.0,
        t_server_s=10.0,
        tracking_state="tracking",
        frame="arcore_opengl",
        position=Vec3(x=-p_ros[1], y=p_ros[2], z=-p_ros[0]),
        orientation=QuatXYZW(x=-q_ros[1], y=q_ros[2], z=-q_ros[0], w=q_ros[3]),
        omega_z_radps=0.0,
    )
    mgr.ingest_pose_packet(pkt0)
    assert mgr.zero_home(origin_x=1.0, origin_y=-0.5) is True

    interp = mgr.get_base_pose(10.0)
    assert interp.ok is True
    assert interp.position[0] == pytest.approx(1.0, abs=1e-6)
    assert interp.position[1] == pytest.approx(-0.5, abs=1e-6)
    assert interp.roll_rad == pytest.approx(0.0, abs=1e-6)
    assert interp.pitch_rad == pytest.approx(0.0, abs=1e-6)
    assert interp.yaw_rad == pytest.approx(0.0, abs=1e-6)

    # Drive 1.0 m forward along rover's initial heading (yaw0): must appear as +1.0 m along world +X
    dx_fwd = 1.0
    t_base_1 = Transform3D.from_xyz_rpy(
        2.5 + dx_fwd * math.cos(yaw0),
        -1.3 + dx_fwd * math.sin(yaw0),
        0.4,
        roll0,
        pitch0,
        yaw0,
    )
    t_phone_1 = t_base_1 @ mgr.t_base_phone
    p1 = t_phone_1.translation
    q1 = rotmat_to_quat(t_phone_1.rotation)
    pkt1 = PosePacket(
        seq=2,
        t_client_ms=1100.0,
        t_server_s=10.1,
        tracking_state="tracking",
        frame="arcore_opengl",
        position=Vec3(x=-p1[1], y=p1[2], z=-p1[0]),
        orientation=QuatXYZW(x=-q1[1], y=q1[2], z=-q1[0], w=q1[3]),
        omega_z_radps=0.0,
    )
    mgr.ingest_pose_packet(pkt1)
    interp1 = mgr.get_base_pose(10.1)
    assert interp1.ok is True
    assert interp1.position[0] == pytest.approx(2.0, abs=1e-5)
    assert interp1.position[1] == pytest.approx(-0.5, abs=1e-5)
    assert interp1.roll_rad == pytest.approx(0.0, abs=1e-5)
    assert interp1.pitch_rad == pytest.approx(0.0, abs=1e-5)
    assert interp1.yaw_rad == pytest.approx(0.0, abs=1e-5)


def test_pose_ring_buffer_slerp_clock_sync_and_gates() -> None:
    # NTP clock sync
    cs = ClockSyncEstimator()
    # Client is 500 ms behind server; RTT = (1030 - 1000) - (1516 - 1510) = 24 ms
    offset_ms, rtt_ms = cs.update(t0=1000.0, t1=1510.0, t2=1516.0, t3=1030.0)
    assert rtt_ms == pytest.approx(24.0, abs=1e-6)
    assert offset_ms == pytest.approx(498.0, abs=1e-6)
    assert cs.client_ms_to_server_s(2000.0) == pytest.approx(2.498, abs=1e-6)

    buf = PoseRingBuffer(window_s=5.0, max_pose_age_s=0.12, max_omega_z_radps=0.65)
    assert buf.interpolate(1.0).reason == "empty"

    # Verify 5s sliding window eviction
    for k in range(10):
        buf.push(t_s=float(k), position=(float(k), 0.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0), omega_z_radps=0.0)
    assert buf._samples[0].t_s >= 9.0 - 5.0

    # Linear + SLERP interpolation (including antipodal quaternion sign flip)
    buf.clear()
    q0 = rotmat_to_quat(euler_to_rotmat(0.0, 0.0, 0.0))
    q1 = -rotmat_to_quat(euler_to_rotmat(0.0, 0.0, math.radians(60.0)))
    buf.push(t_s=10.0, position=(0.0, 0.0, 0.0), quat_xyzw=q0, tracking_state="tracking", omega_z_radps=0.2)
    buf.push(t_s=10.1, position=(1.0, 2.0, 0.0), quat_xyzw=q1, tracking_state="tracking", omega_z_radps=0.2)

    mid = buf.interpolate(10.05)
    assert mid.ok is True
    np.testing.assert_allclose(mid.position, np.array([0.5, 1.0, 0.0]), atol=1e-9)
    assert math.degrees(mid.yaw_rad) == pytest.approx(30.0, abs=1e-6)

    # Gate 1: |t_tof - t_pose| > 0.12 s
    assert buf.interpolate(10.25).reason == "age"
    assert buf.interpolate(9.80).reason == "age"

    # Gate 2: |omega_z| > 0.65 rad/s (motion blur)
    buf.push(t_s=10.2, position=(2.0, 2.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0), tracking_state="tracking", omega_z_radps=0.70)
    assert buf.interpolate(10.15).reason == "blur"
    assert buf.interpolate(10.2).reason == "blur"

    # Gate 3: tracking_state != "tracking"
    buf.push(t_s=10.3, position=(2.1, 2.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0), tracking_state="limited", omega_z_radps=0.0)
    assert buf.interpolate(10.3).reason == "tracking"


def test_vl53l5cx_ray_lut_and_validity_filter() -> None:
    lut8 = get_vl53l5cx_ray_lut(64)
    assert lut8.shape == (64, 3)
    norms = np.linalg.norm(lut8, axis=1)
    np.testing.assert_allclose(norms, np.ones(64), atol=1e-12)

    expected_angles = [-19.6875, -14.0625, -8.4375, -2.8125, 2.8125, 8.4375, 14.0625, 19.6875]
    row0_azim_deg = sorted(math.degrees(math.atan2(lut8[c, 1], lut8[c, 0])) for c in range(8))
    np.testing.assert_allclose(row0_azim_deg, expected_angles, atol=1e-9)

    col0_elev_deg = sorted(math.degrees(math.atan2(lut8[r * 8, 2], lut8[r * 8, 0])) for r in range(8))
    np.testing.assert_allclose(col0_elev_deg, expected_angles, atol=1e-9)

    lut4 = build_vl53l5cx_ray_lut(4, 45.0)
    assert lut4.shape == (16, 3)

    # Validity filter: target_status in (5, 9) and 0.08 <= dist_m <= 3.50
    pose_mgr = PoseTransformManager.from_yaml(CONFIG_PATH, rover_profile="2wd")
    pose_mgr.ingest_pose_packet(_make_pose_pkt(1, 10.0, 0.0, 0.0, 0.18))
    grid = OccupancyGridEngine.from_yaml(CONFIG_PATH, rover_profile="2wd")

    dists_mm = [1500.0] * 64
    statuses = [255] * 64
    # Valid: status 5 and status 9 within [80, 3500] mm
    statuses[0] = 5
    dists_mm[0] = 1200.0
    statuses[1] = 9
    dists_mm[1] = 80.0   # exact lower bound 0.08 m
    statuses[2] = 5
    dists_mm[2] = 3500.0  # exact upper bound 3.50 m
    # Rejections:
    statuses[3] = 5
    dists_mm[3] = 79.0    # < 0.08 m
    statuses[4] = 9
    dists_mm[4] = 3510.0  # > 3.50 m
    statuses[5] = 0       # invalid status 0
    dists_mm[5] = 1000.0
    statuses[6] = 255     # invalid status 255
    dists_mm[6] = 1000.0

    pkt = ToFPacket(seq=1, t_sensor_s=10.0, resolution=64, distances_mm=dists_mm, target_status=statuses)
    res = grid.integrate_tof_packet(pkt, pose_mgr)
    assert res["accepted"] is True
    assert res["valid_rays"] == 3
    assert grid.point_count_3d == 3


def test_3d_z_clipping_preserves_walls_and_3d_ply_points() -> None:
    pose_mgr = PoseTransformManager(
        t_base_phone=Transform3D.identity(),
        t_base_tof=Transform3D.from_xyz_rpy(0.0, 0.0, 0.20, 0.0, 0.0, 0.0),
    )
    pose_mgr.ingest_pose_packet(_make_pose_pkt(1, 10.0, 0.0, 0.0, 0.0))
    grid = OccupancyGridEngine.from_yaml(CONFIG_PATH, rover_profile="2wd")

    lut = get_vl53l5cx_ray_lut(64)
    # Find a horizontal-band ray, a steep downward ray (floor z < 0.05), and a steep upward ray (ceiling z > 0.45)
    floor_idx = int(np.argmin(lut[:, 2]))  # -19.6875 deg elev -> hits floor z < 0.05 at ~0.59m
    ceil_idx = int(np.argmax(lut[:, 2]))   # +19.6875 deg elev -> hits ceiling z > 0.45 beyond ~0.74m
    mid_idx = 3 * 8 + 3                    # +2.8125 deg elev, +2.8125 deg azim -> in [0.05, 0.45]

    # Step 1: mark a wall at 1.5 m along mid_idx ray
    dists = [4000.0] * 64
    stats = [255] * 64
    dists[mid_idx] = 1500.0
    stats[mid_idx] = 5
    grid.integrate_tof_packet(ToFPacket(seq=1, t_sensor_s=10.0, distances_mm=dists, target_status=stats), pose_mgr)
    wall_pt = lut[mid_idx] * 1.5
    wc, wr = grid.world_to_grid(float(wall_pt[0]), float(wall_pt[1]))
    assert grid.log_odds[wr, wc] > 0.0
    lo_before = float(grid.log_odds[wr, wc])

    # Step 2: send floor hit (d=2.0m -> z = 0.20 + 2.0 * sin(-19.6875) < 0) and ceiling hit (d=2.0m -> z > 0.8)
    # Note floor ray travels past wall distance without marking obstacle or erasing the wall!
    dists2 = [4000.0] * 64
    stats2 = [255] * 64
    dists2[floor_idx] = 2000.0
    stats2[floor_idx] = 5
    dists2[ceil_idx] = 2000.0
    stats2[ceil_idx] = 9
    res2 = grid.integrate_tof_packet(
        ToFPacket(seq=2, t_sensor_s=10.0, distances_mm=dists2, target_status=stats2),
        pose_mgr,
    )
    assert res2["accepted"] is True
    assert res2["valid_rays"] == 2
    assert res2["grid_hits"] == 0  # neither floor nor ceiling marks a 2D obstacle!

    # Wall must NOT be erased; floor & ceiling endpoints must NOT be marked occupied in 2D grid
    assert float(grid.log_odds[wr, wc]) == pytest.approx(lo_before, abs=1e-6)
    floor_pt = lut[floor_idx] * 2.0
    fc, fr = grid.world_to_grid(float(floor_pt[0]), float(floor_pt[1]))
    assert grid.log_odds[fr, fc] == pytest.approx(0.0, abs=1e-6)
    ceil_pt = lut[ceil_idx] * 2.0
    cc, cr = grid.world_to_grid(float(ceil_pt[0]), float(ceil_pt[1]))
    assert grid.log_odds[cr, cc] == pytest.approx(0.0, abs=1e-6)

    # All 3 valid 3D points (1 wall + 1 floor + 1 ceiling) must enter the 3D PLY buffer
    pts_3d = grid.get_points_3d()
    assert pts_3d.shape == (3, 4)
    assert np.min(pts_3d[:, 2]) < 0.05
    assert np.max(pts_3d[:, 2]) > 0.45


def test_dual_ultrasonics_front_and_rear_mark_2d_grid() -> None:
    pose_mgr = PoseTransformManager.from_yaml(CONFIG_PATH, rover_profile="2wd")
    pose_mgr.ingest_pose_packet(_make_pose_pkt(1, 10.0, 0.0, 0.0, 0.18))
    grid = OccupancyGridEngine.from_yaml(CONFIG_PATH, rover_profile="2wd")

    # Front US at x=+0.105, Rear US at x=-0.105, z=0.075 (in [0.05, 0.45])
    pkt = UltrasonicPacket(seq=1, t_sensor_s=10.0, front_mm=800.0, rear_mm=600.0)
    res = grid.integrate_ultrasonic_packet(pkt, pose_mgr)
    assert res["accepted"] is True
    assert res["us_hits"] == 6  # 3 cone rays front + 3 cone rays rear

    cf, rf = grid.world_to_grid(0.105 + 0.80, 0.0)
    cr, rr = grid.world_to_grid(-0.105 - 0.60, 0.0)
    assert grid.log_odds[rf, cf] > 0.0
    assert np.max(grid.log_odds[max(0, rr - 1) : rr + 2, cr]) > 0.0

    # Verify Mecanum offsets too
    grid_mec = OccupancyGridEngine.from_yaml(CONFIG_PATH, rover_profile="mecanum")
    res_m = grid_mec.integrate_ultrasonic_packet(pkt, pose_mgr)
    assert res_m["accepted"] is True
    cfm, rfm = grid_mec.world_to_grid(0.125 + 0.80, 0.0)
    assert grid_mec.log_odds[rfm, cfm] > 0.0


def test_bresenham_log_odds_clamping_and_virtual_walls() -> None:
    line = bresenham_line(0, 0, 4, 2)
    assert line[0] == (0, 0)
    assert line[-1] == (4, 2)

    pose_mgr = PoseTransformManager(
        t_base_phone=Transform3D.identity(),
        t_base_tof=Transform3D.from_xyz_rpy(0.0, 0.0, 0.20, 0.0, 0.0, 0.0),
    )
    pose_mgr.ingest_pose_packet(_make_pose_pkt(1, 10.0, 0.0, 0.0, 0.0))
    grid = OccupancyGridEngine.from_yaml(CONFIG_PATH, rover_profile="2wd")

    mid_idx = 3 * 8 + 3
    dists = [4000.0] * 64
    stats = [255] * 64
    dists[mid_idx] = 1.0 * 1000.0
    stats[mid_idx] = 5
    pkt = ToFPacket(seq=1, t_sensor_s=10.0, distances_mm=dists, target_status=stats)

    grid.integrate_tof_packet(pkt, pose_mgr)
    hit_pt = get_vl53l5cx_ray_lut(64)[mid_idx] * 1.0
    hc, hr = grid.world_to_grid(float(hit_pt[0]), float(hit_pt[1]))
    fc, fr = grid.world_to_grid(0.4, 0.02)
    assert float(grid.log_odds[hr, hc]) == pytest.approx(0.85, abs=1e-5)
    assert float(grid.log_odds[fr, fc]) == pytest.approx(-0.35, abs=1e-5)

    # Clamp bounds [-4.0, +6.0]
    for k in range(2, 25):
        grid.integrate_tof_packet(pkt, pose_mgr)
    assert float(grid.log_odds[hr, hc]) == pytest.approx(6.0, abs=1e-5)
    assert float(grid.log_odds[fr, fc]) == pytest.approx(-4.0, abs=1e-5)

    # Virtual wall draw / erase / clear burn-in
    vw_count = grid.apply_virtual_wall(VirtualWallStroke(action="draw", x0_m=-0.5, y0_m=-0.5, x1_m=0.5, y1_m=-0.5, width_m=0.06))
    assert vw_count > 0
    vc, vr = grid.world_to_grid(0.0, -0.5)
    assert grid.get_trinary_grid(include_virtual_walls=True)[vr, vc] == 0
    assert grid.get_trinary_grid(include_virtual_walls=False)[vr, vc] == 205

    grid.apply_virtual_wall(VirtualWallStroke(action="erase", x0_m=-0.1, y0_m=-0.5, x1_m=0.1, y1_m=-0.5, width_m=0.10))
    assert grid.get_trinary_grid(include_virtual_walls=True)[vr, vc] == 205

    assert grid.apply_virtual_wall(VirtualWallStroke(action="clear")) == 0
    assert grid.virtual_wall_count == 0


def test_nav2_pgm_orientation_trinary_ply_and_costmap_overlays(tmp_path: Path) -> None:
    pose_mgr = PoseTransformManager(
        t_base_phone=Transform3D.identity(),
        t_base_tof=Transform3D.from_xyz_rpy(0.0, 0.0, 0.20, 0.0, 0.0, 0.0),
    )
    pose_mgr.ingest_pose_packet(_make_pose_pkt(1, 10.0, 0.0, 0.0, 0.0))
    grid = OccupancyGridEngine.from_yaml(CONFIG_PATH, rover_profile="2wd")

    # Place distinct occupied virtual wall at NORTH (+y = +1.5 m) and free cells near origin
    # Burn occupied cell directly at (x=0.5, y=+1.5) via ToF hits facing +90 deg (+Y)
    pose_mgr.ingest_pose_packet(_make_pose_pkt(2, 10.05, 0.0, 0.0, 0.0, yaw=math.pi / 2.0))
    mid_idx = 3 * 8 + 3
    dists = [4000.0] * 64
    stats = [255] * 64
    dists[mid_idx] = 1500.0
    stats[mid_idx] = 5
    for k in range(6):
        grid.integrate_tof_packet(ToFPacket(seq=k + 1, t_sensor_s=10.05, distances_mm=dists, target_status=stats), pose_mgr)

    exporter = MapExporter(exports_dir=tmp_path, config_path=CONFIG_PATH)
    res = exporter.export(grid, MapExportRequest(map_name="orient_test", resolution=0.02, rover_profile="both"))
    assert res.ok is True
    assert res.resolution == pytest.approx(0.02)

    w, h, maxval, pgm = _parse_pgm_p5(Path(res.pgm_path))
    assert maxval == 255
    assert (w, h) == (grid.width_px, grid.height_px)
    assert set(np.unique(pgm)).issubset({0, 205, 254})
    assert 0 in pgm and 254 in pgm and 205 in pgm

    # Verify PGM row 0 == y_max (NOT flipped upside-down!)
    # Hit around y ~ +1.5 m must appear in upper half of PGM (pgm_row < h // 2),
    # whereas internal grid has row > h // 2.
    occ_rows, occ_cols = np.where(pgm == 0)
    assert occ_rows.size > 0
    for r_pgm in occ_rows:
        y_world = grid.origin_y_m + (float(h - 1 - r_pgm) + 0.5) * grid.resolution
        assert y_world > 1.0

    # Verify YAML metadata
    with open(res.yaml_path, "r", encoding="utf-8") as fh:
        meta = yaml.safe_load(fh)
    assert meta["image"] == "orient_test.pgm"
    assert meta["mode"] == "trinary"
    assert meta["resolution"] == pytest.approx(0.02)
    assert meta["negate"] == 0
    assert meta["origin"] == pytest.approx([grid.origin_x_m, grid.origin_y_m, 0.0], abs=1e-5)

    # Verify ASCII PLY header & points
    assert res.ply_path is not None
    ply_lines = Path(res.ply_path).read_text(encoding="utf-8").splitlines()
    assert ply_lines[0] == "ply"
    assert ply_lines[1] == "format ascii 1.0"
    assert f"element vertex {res.point_count_3d}" in ply_lines
    assert "end_header" in ply_lines
    end_idx = ply_lines.index("end_header")
    assert len(ply_lines) == end_idx + 1 + res.point_count_3d

    # Also verify binary_little_endian PLY
    res_bin = exporter.export(
        grid,
        MapExportRequest(map_name="orient_bin", resolution=0.02, rover_profile="both"),
        ply_format="binary_little_endian",
    )
    assert res_bin.ply_path is not None
    raw_bin = Path(res_bin.ply_path).read_bytes()
    hdr_end = raw_bin.index(b"end_header\n") + len(b"end_header\n")
    assert b"format binary_little_endian 1.0" in raw_bin[:hdr_end]
    assert len(raw_bin) - hdr_end == res_bin.point_count_3d * 16

    # Verify BOTH 2wd_costmap_overlay.yaml and mecanum_costmap_overlay.yaml
    assert res.overlay_2wd_path is not None and Path(res.overlay_2wd_path).name == "2wd_costmap_overlay.yaml"
    assert res.overlay_mecanum_path is not None and Path(res.overlay_mecanum_path).name == "mecanum_costmap_overlay.yaml"
    ov_2wd = build_2wd_costmap_overlay(CONFIG_PATH)
    ov_mec = build_mecanum_costmap_overlay(CONFIG_PATH)
    assert ov_2wd["holonomic"] is False
    assert ov_2wd["narrow_corridor_guard"]["dead_end_pocket_min_width_m"] == pytest.approx(0.315)
    assert ov_mec["holonomic"] is True
    assert ov_mec["holonomic_clearance"]["inflation_radius_m"] == pytest.approx(0.200)


def test_binary_ingestors_222b_and_16b_roundtrip() -> None:
    tof_vals = [1200 + (i % 8) * 10 for i in range(64)]
    hdr_body = TELEM_STRUCT.pack(
        ROVER2WD_SOF0,
        ROVER2WD_SOF1,
        PKT_ROVER_TO_PC_TELEM,
        0,
        42,
        123456,
        0,
        STATUS_TOF_OK,
        0,
        64,
        *([0.0] * 5),
        0,
        0,
        0,
        0,
        *([0.0] * 10),
        0,
        0,
        0,
        *tof_vals,
        0,
    )
    pkt_222 = hdr_body[:-2] + struct.pack("<H", crc16_ccitt(hdr_body[:-2]))
    assert len(pkt_222) == 222
    decoded = decode_rover_telemetry_222b(pkt_222, rx_time_s=50.0, rover_profile="2wd")
    assert decoded is not None and decoded.seq == 42 and decoded.distances_mm[0] == 1200.0

    aux_body = AUX_STRUCT.pack(
        ROVER2WD_SOF0,
        PKT_ROVER_TO_PC_AUX,
        7,
        450,
        820,
        0,
        AUX_SENS_US_FRONT | AUX_SENS_US_REAR,
        0,
        0,
        0,
    )
    pkt_16 = aux_body[:-2] + struct.pack("<H", crc16_ccitt(aux_body[:-2]))
    assert len(pkt_16) == 16
    decoded_aux = decode_rover_aux_16b(pkt_16, rx_time_s=50.1)
    assert decoded_aux is not None
    assert decoded_aux.front_mm == pytest.approx(820.0)
    assert decoded_aux.rear_mm == pytest.approx(450.0)

    parser = SerialStreamParser()
    pkts = parser.feed(b"boot log line\n" + pkt_222[:100])
    assert pkts == []
    pkts2 = parser.feed(pkt_222[100:] + pkt_16)
    assert len(pkts2) == 2


def test_synthetic_room_simulator_full_loop_closure(tmp_path: Path) -> None:
    sim = SyntheticRoomSimulator(
        rover_profile="2wd",
        room_half_extent_m=2.0,
        resolution=64,
        pose_frame="arcore_opengl",
    )
    pose_mgr = PoseTransformManager.from_yaml(CONFIG_PATH, rover_profile="2wd")
    grid = OccupancyGridEngine.from_yaml(CONFIG_PATH, rover_profile="2wd")

    # Full closed loop: omega = 0.30 rad/s -> T = 2*pi/0.30 ~ 20.94 s -> 315 steps @ 15 Hz
    steps = sim.generate_steps(n_steps=315, dt_s=1.0 / 15.0)
    for pose_pkt, tof_pkt, _ in steps:
        pose_mgr.ingest_pose_packet(pose_pkt)
        res = grid.integrate_tof_packet(tof_pkt, pose_mgr)
        assert res["accepted"] is True

    assert grid.tof_accepted_frames == 315
    assert grid.tof_rejected_blur == 0
    assert grid.tof_rejected_age == 0
    assert grid.tof_rejected_tracking == 0

    trinary = grid.get_trinary_grid(include_virtual_walls=False)
    occ_r, occ_c = np.where(trinary == 0)
    assert occ_r.size > 100

    # Convert occupied cell centers back to world coords and verify walls stay crisp near +/-2.0m
    # and pillar near (-1.02, 0.87) + low block near (1.15, 0.0) are detected without smeared walls outside room
    xs = grid.origin_x_m + (occ_c.astype(np.float64) + 0.5) * grid.resolution
    ys = grid.origin_y_m + (occ_r.astype(np.float64) + 0.5) * grid.resolution

    # No spurious occupied wall smeared well outside the 2.0m room (+0.10m wall thickness + 0.04m margin)
    assert np.max(np.abs(xs)) <= 2.16
    assert np.max(np.abs(ys)) <= 2.16

    # All four perimeter walls around +/-2.0 m are hit
    assert np.any((xs >= 1.96) & (xs <= 2.12))
    assert np.any((xs <= -1.96) & (xs >= -2.12))
    assert np.any((ys >= 1.96) & (ys <= 2.12))
    assert np.any((ys <= -1.96) & (ys >= -2.12))

    # Interior tall pillar [-1.20, -0.85] x [0.70, 1.05] is mapped
    pillar_hits = (xs >= -1.24) & (xs <= -0.81) & (ys >= 0.66) & (ys <= 1.09)
    assert np.count_nonzero(pillar_hits) >= 4

    # Interior low block [0.95, 1.35] x [-0.35, 0.35] is mapped
    block_hits = (xs >= 0.91) & (xs <= 1.39) & (ys >= -0.39) & (ys <= 0.39)
    assert np.count_nonzero(block_hits) >= 4

    # Trajectory loop closes cleanly (start vs end near (0.40, 0.0))
    assert len(grid.trajectory) > 20
    start_xy = np.array(grid.trajectory[0][:2])
    end_xy = np.array(grid.trajectory[-1][:2])
    assert float(np.linalg.norm(end_xy - start_xy)) < 0.15

    # Export full room map
    exporter = MapExporter(exports_dir=tmp_path, config_path=CONFIG_PATH)
    exp = exporter.export(grid, MapExportRequest(map_name="sim_room", resolution=0.02, rover_profile="both"))
    assert exp.occupied_cells > 100
    assert exp.free_cells > 1000
    assert exp.point_count_3d > 5000


def test_landscape_phone_mount_presets_and_api_endpoint() -> None:
    import importlib.util
    from fastapi.testclient import TestClient

    srv_mod = sys.modules.get("server")
    if srv_mod is not None and not hasattr(srv_mod, "__path__"):
        sys.modules.pop("server", None)
    if str(REPO_ROOT) in sys.path:
        sys.path.remove(str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT))
    app_spec = importlib.util.spec_from_file_location("vio_server_app", REPO_ROOT / "server" / "app.py")
    assert app_spec is not None and app_spec.loader is not None
    app_mod = importlib.util.module_from_spec(app_spec)
    app_spec.loader.exec_module(app_mod)
    create_app = app_mod.create_app

    mgr = PoseTransformManager.from_yaml(CONFIG_PATH, rover_profile="2wd")
    assert mgr.phone_mount_preset == "landscape_upright_forward"
    r_mat = mgr.t_base_phone.rotation
    assert np.linalg.det(r_mat) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(r_mat.T @ r_mat, np.eye(3), atol=1e-12)

    app = create_app(rover_profile="2wd", tof_source="none", config_path=CONFIG_PATH)
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["phone_mount_preset"] == "landscape_upright_forward"

        r_switch = client.post("/api/phone_preset", json={"preset": "landscape_flat_screen_up"})
        assert r_switch.status_code == 200
        assert r_switch.json()["preset"] == "landscape_flat_screen_up"
        assert "landscape_upright_tilted_15deg" in r_switch.json()["available"]

        r_health2 = client.get("/api/health")
        assert r_health2.status_code == 200
        assert r_health2.json()["phone_mount_preset"] == "landscape_flat_screen_up"

        r_bad = client.post("/api/phone_preset", json={"preset": "nonexistent_mount"})
        assert r_bad.status_code == 400

        r_arcore = client.get("/arcore")
        assert r_arcore.status_code == 200
        assert "landscape_upright_forward" in r_arcore.text


def test_camera_free_onboard_pose_and_tof_mapping_via_ws() -> None:
    import importlib.util
    import json
    import time
    from fastapi.testclient import TestClient

    srv_mod = sys.modules.get("server")
    if srv_mod is not None and not hasattr(srv_mod, "__path__"):
        sys.modules.pop("server", None)
    if str(REPO_ROOT) in sys.path:
        sys.path.remove(str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT))
    app_spec = importlib.util.spec_from_file_location("vio_server_app_nocam", REPO_ROOT / "server" / "app.py")
    assert app_spec is not None and app_spec.loader is not None
    app_mod = importlib.util.module_from_spec(app_spec)
    app_spec.loader.exec_module(app_mod)

    app = app_mod.create_app(rover_profile="2wd", tof_source="none", config_path=CONFIG_PATH)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/tof") as ws_tof:
            for k in range(4):
                pkt = {
                    "type": "tof",
                    "seq": k + 1,
                    "t_sensor_s": time.time(),
                    "rover_profile": "2wd",
                    "resolution": 64,
                    "distances_mm": [1200.0] * 64,
                    "target_status": [5] * 64,
                    "front_us_mm": 1180.0,
                    "rear_us_mm": 1450.0,
                    "onboard_pose": {
                        "x_m": 0.12 * k,
                        "y_m": 0.0,
                        "z_m": 0.0,
                        "roll_deg": 0.0,
                        "pitch_deg": 0.0,
                        "yaw_rad": 0.0,
                        "omega_z_radps": 0.15,
                    },
                }
                ws_tof.send_text(json.dumps(pkt))
            time.sleep(0.15)
            h = client.get("/api/health").json()
            assert h["arcore_connected"] is False
            assert h["onboard_pose_connected"] is True
            assert h["pose_source"] == "onboard_slam"
            assert h["point_count_3d"] > 0

        with client.websocket_connect("/ws/ui") as ws_ui:
            st_msg = json.loads(ws_ui.receive_text())
            map_msg = json.loads(ws_ui.receive_text())
            assert st_msg["pose_source"] == "onboard_slam"
            assert st_msg["tof_accepted_frames"] >= 4
            assert st_msg["tof_rejected_age"] == 0
            assert any(v > 50 for v in map_msg["data"])
