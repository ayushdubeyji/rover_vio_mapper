"""0.02 m/px 2D log-odds occupancy grid engine, 3D point cloud buffer, ultrasonic cone fusion, and virtual walls."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import yaml

from contracts.schemas import (
    DEFAULT_MAP_RESOLUTION_M,
    ToFPacket,
    UltrasonicPacket,
    VirtualWallStroke,
    validate_map_resolution,
)
from mapper.transforms import (
    InterpolatedPose,
    PoseTransformManager,
    Transform3D,
    get_vl53l5cx_ray_lut,
    wrap_angle_pi,
)


def bresenham_line(c0: int, r0: int, c1: int, r1: int) -> list[tuple[int, int]]:
    """Integer Bresenham line from (c0, r0) to (c1, r1) inclusive."""
    points: list[tuple[int, int]] = []
    dc = abs(c1 - c0)
    dr = abs(r1 - r0)
    sc = 1 if c0 < c1 else -1
    sr = 1 if r0 < r1 else -1
    err = dc - dr
    c, r = c0, r0
    while True:
        points.append((c, r))
        if c == c1 and r == r1:
            break
        e2 = 2 * err
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr
    return points


class OccupancyGridEngine:
    """2D log-odds occupancy grid + capped 3D point cloud buffer + virtual wall overlay."""

    def __init__(
        self,
        resolution: float = DEFAULT_MAP_RESOLUTION_M,
        width_m: float = 12.0,
        height_m: float = 12.0,
        origin_x_m: float = -6.0,
        origin_y_m: float = -6.0,
        z_clip_min_m: float = 0.05,
        z_clip_max_m: float = 0.45,
        log_odds_occ: float = 0.85,
        log_odds_free: float = -0.35,
        log_odds_min: float = -4.0,
        log_odds_max: float = 6.0,
        occupied_thresh: float = 0.65,
        free_thresh: float = 0.196,
        tof_valid_statuses: tuple[int, ...] = (5, 9),
        tof_min_dist_m: float = 0.08,
        tof_max_dist_m: float = 3.50,
        max_points_3d: int = 500_000,
        rover_profile: Literal["2wd", "mecanum"] = "2wd",
        t_base_us_front: Optional[Transform3D] = None,
        t_base_us_rear: Optional[Transform3D] = None,
        us_min_dist_m: float = 0.04,
        us_max_dist_m: float = 2.50,
        us_cone_half_angle_deg: float = 6.0,
    ) -> None:
        self.resolution: float = validate_map_resolution(resolution)
        self.origin_x_m: float = float(origin_x_m)
        self.origin_y_m: float = float(origin_y_m)
        self.width_px: int = max(1, int(round(float(width_m) / self.resolution)))
        self.height_px: int = max(1, int(round(float(height_m) / self.resolution)))

        self.z_clip_min_m = float(z_clip_min_m)
        self.z_clip_max_m = float(z_clip_max_m)
        self.log_odds_occ = float(log_odds_occ)
        self.log_odds_free = float(log_odds_free)
        self.log_odds_min = float(log_odds_min)
        self.log_odds_max = float(log_odds_max)
        self.occupied_thresh = float(occupied_thresh)
        self.free_thresh = float(free_thresh)

        self.tof_valid_statuses = tuple(int(s) for s in tof_valid_statuses)
        self.tof_min_dist_m = float(tof_min_dist_m)
        self.tof_max_dist_m = float(tof_max_dist_m)
        self.rover_profile: Literal["2wd", "mecanum"] = rover_profile

        if t_base_us_front is not None:
            self.t_base_us_front = t_base_us_front
        elif rover_profile == "mecanum":
            self.t_base_us_front = Transform3D.from_xyz_rpy(0.125, 0.0, 0.075, 0.0, 0.0, 0.0)
        else:
            self.t_base_us_front = Transform3D.from_xyz_rpy(0.105, 0.0, 0.075, 0.0, 0.0, 0.0)

        if t_base_us_rear is not None:
            self.t_base_us_rear = t_base_us_rear
        elif rover_profile == "mecanum":
            self.t_base_us_rear = Transform3D.from_xyz_rpy(-0.125, 0.0, 0.075, 0.0, 0.0, math.pi)
        else:
            self.t_base_us_rear = Transform3D.from_xyz_rpy(-0.105, 0.0, 0.075, 0.0, 0.0, math.pi)

        self.us_min_dist_m = float(us_min_dist_m)
        self.us_max_dist_m = float(us_max_dist_m)
        self.us_cone_half_angle_rad = math.radians(float(us_cone_half_angle_deg))

        self.log_odds: np.ndarray = np.zeros((self.height_px, self.width_px), dtype=np.float32)
        self.virtual_wall_mask: np.ndarray = np.zeros((self.height_px, self.width_px), dtype=bool)
        self._virtual_wall_ops: list[VirtualWallStroke] = []

        self.max_points_3d = max(1, int(max_points_3d))
        self._points_3d = np.empty((self.max_points_3d, 4), dtype=np.float32)
        self._points_write_idx: int = 0
        self._points_count: int = 0

        self.trajectory: list[list[float]] = []
        self.latest_tof_grid_mm: list[float] = []
        self.latest_tof_status: list[int] = []
        self.latest_front_us_mm: Optional[float] = None
        self.latest_rear_us_mm: Optional[float] = None

        self.tof_accepted_frames: int = 0
        self.tof_rejected_blur: int = 0
        self.tof_rejected_age: int = 0
        self.tof_rejected_tracking: int = 0
        self.us_accepted_frames: int = 0

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path,
        rover_profile: Literal["2wd", "mecanum"] = "2wd",
    ) -> "OccupancyGridEngine":
        with open(yaml_path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        m = cfg.get("mapping", {})
        tof = cfg.get("tof_vl53l5cx", {})
        rover_cfg = cfg["rovers"][rover_profile]
        us_cfg = rover_cfg.get("ultrasonics", {})
        front_cfg = us_cfg.get("front_0deg", {})
        rear_cfg = us_cfg.get("rear_180deg", {})
        return cls(
            resolution=float(m.get("resolution", DEFAULT_MAP_RESOLUTION_M)),
            width_m=float(m.get("width_m", 12.0)),
            height_m=float(m.get("height_m", 12.0)),
            origin_x_m=float(m.get("origin_x_m", -6.0)),
            origin_y_m=float(m.get("origin_y_m", -6.0)),
            z_clip_min_m=float(m.get("z_clip_min_m", 0.05)),
            z_clip_max_m=float(m.get("z_clip_max_m", 0.45)),
            log_odds_occ=float(m.get("log_odds_occ", 0.85)),
            log_odds_free=float(m.get("log_odds_free", -0.35)),
            log_odds_min=float(m.get("log_odds_min", -4.0)),
            log_odds_max=float(m.get("log_odds_max", 6.0)),
            occupied_thresh=float(m.get("occupied_thresh", 0.65)),
            free_thresh=float(m.get("free_thresh", 0.196)),
            tof_valid_statuses=tuple(int(s) for s in tof.get("valid_statuses", [5, 9])),
            tof_min_dist_m=float(tof.get("min_dist_m", 0.08)),
            tof_max_dist_m=float(tof.get("max_dist_m", 3.50)),
            rover_profile=rover_profile,
            t_base_us_front=Transform3D.from_dict(front_cfg) if front_cfg else None,
            t_base_us_rear=Transform3D.from_dict(rear_cfg) if rear_cfg else None,
            us_min_dist_m=float(front_cfg.get("min_dist_m", 0.04)),
            us_max_dist_m=float(front_cfg.get("max_dist_m", 2.50)),
        )

    def reset_map(self) -> None:
        self.log_odds.fill(0.0)
        self.virtual_wall_mask.fill(False)
        self._virtual_wall_ops.clear()
        self._points_write_idx = 0
        self._points_count = 0
        self.trajectory.clear()
        self.latest_tof_grid_mm.clear()
        self.latest_tof_status.clear()
        self.latest_front_us_mm = None
        self.latest_rear_us_mm = None
        self.tof_accepted_frames = 0
        self.tof_rejected_blur = 0
        self.tof_rejected_age = 0
        self.tof_rejected_tracking = 0
        self.us_accepted_frames = 0

    def world_to_grid(self, x_m: float, y_m: float) -> tuple[int, int]:
        col = int(math.floor((float(x_m) - self.origin_x_m) / self.resolution))
        row = int(math.floor((float(y_m) - self.origin_y_m) / self.resolution))
        return col, row

    def grid_to_world(self, col: int, row: int) -> tuple[float, float]:
        x_m = self.origin_x_m + (float(col) + 0.5) * self.resolution
        y_m = self.origin_y_m + (float(row) + 0.5) * self.resolution
        return x_m, y_m

    def _ensure_bounds(self, min_x_m: float, max_x_m: float, min_y_m: float, max_y_m: float) -> None:
        c_min, r_min = self.world_to_grid(min_x_m, min_y_m)
        c_max, r_max = self.world_to_grid(max_x_m, max_y_m)

        pad_chunk = 100  # 2.0 m @ 0.02 m/px
        pad_left = ((abs(c_min) // pad_chunk) + 1) * pad_chunk if c_min < 0 else 0
        pad_bottom = ((abs(r_min) // pad_chunk) + 1) * pad_chunk if r_min < 0 else 0
        pad_right = (((c_max - self.width_px) // pad_chunk) + 1) * pad_chunk if c_max >= self.width_px else 0
        pad_top = (((r_max - self.height_px) // pad_chunk) + 1) * pad_chunk if r_max >= self.height_px else 0

        if pad_left == 0 and pad_right == 0 and pad_bottom == 0 and pad_top == 0:
            return

        new_h = self.height_px + pad_bottom + pad_top
        new_w = self.width_px + pad_left + pad_right

        new_grid = np.zeros((new_h, new_w), dtype=np.float32)
        new_grid[pad_bottom : pad_bottom + self.height_px, pad_left : pad_left + self.width_px] = self.log_odds
        self.log_odds = new_grid

        new_vw = np.zeros((new_h, new_w), dtype=bool)
        new_vw[pad_bottom : pad_bottom + self.height_px, pad_left : pad_left + self.width_px] = self.virtual_wall_mask
        self.virtual_wall_mask = new_vw

        self.origin_x_m -= pad_left * self.resolution
        self.origin_y_m -= pad_bottom * self.resolution
        self.width_px = new_w
        self.height_px = new_h

    def _append_points_3d(self, pts_world: np.ndarray, intensities: np.ndarray) -> None:
        n = int(pts_world.shape[0])
        if n == 0:
            return
        if n >= self.max_points_3d:
            pts_world = pts_world[-self.max_points_3d :]
            intensities = intensities[-self.max_points_3d :]
            n = self.max_points_3d

        block = np.empty((n, 4), dtype=np.float32)
        block[:, :3] = pts_world.astype(np.float32, copy=False)
        block[:, 3] = intensities.astype(np.float32, copy=False)

        end_idx = self._points_write_idx + n
        if end_idx <= self.max_points_3d:
            self._points_3d[self._points_write_idx : end_idx] = block
        else:
            first = self.max_points_3d - self._points_write_idx
            self._points_3d[self._points_write_idx :] = block[:first]
            self._points_3d[: n - first] = block[first:]

        self._points_write_idx = end_idx % self.max_points_3d
        self._points_count = min(self.max_points_3d, self._points_count + n)

    def get_points_3d(self) -> np.ndarray:
        """Return contiguous (N, 4) float32 array of (x, y, z, intensity) in chronological order."""
        if self._points_count == 0:
            return np.empty((0, 4), dtype=np.float32)
        if self._points_count < self.max_points_3d:
            return self._points_3d[: self._points_count].copy()
        idx = self._points_write_idx
        return np.vstack((self._points_3d[idx:], self._points_3d[:idx])).copy()

    @property
    def point_count_3d(self) -> int:
        return self._points_count

    def _record_breadcrumb(self, pose: InterpolatedPose) -> None:
        x = float(pose.position[0])
        y = float(pose.position[1])
        yaw = float(pose.yaw_rad)
        if not self.trajectory:
            self.trajectory.append([x, y, yaw])
            return
        lx, ly, lyaw = self.trajectory[-1]
        if math.hypot(x - lx, y - ly) >= 0.03 or abs(wrap_angle_pi(yaw - lyaw)) >= 0.08:
            self.trajectory.append([x, y, yaw])
            if len(self.trajectory) > 5000:
                self.trajectory.pop(0)

    def _record_pose_rejection(self, reason: str) -> None:
        if reason == "blur":
            self.tof_rejected_blur += 1
        elif reason == "tracking":
            self.tof_rejected_tracking += 1
        else:
            self.tof_rejected_age += 1

    def _apply_log_odds_sets(
        self,
        occ_cells: set[tuple[int, int]],
        free_cells: set[tuple[int, int]],
        occ_delta: Optional[float] = None,
        free_delta: Optional[float] = None,
    ) -> None:
        free_only = free_cells - occ_cells
        d_occ = self.log_odds_occ if occ_delta is None else float(occ_delta)
        d_free = self.log_odds_free if free_delta is None else float(free_delta)
        if free_only:
            cols_f, rows_f = zip(*free_only)
            r_idx = np.asarray(rows_f, dtype=np.intp)
            c_idx = np.asarray(cols_f, dtype=np.intp)
            self.log_odds[r_idx, c_idx] = np.clip(
                self.log_odds[r_idx, c_idx] + d_free,
                self.log_odds_min,
                self.log_odds_max,
            )
        if occ_cells:
            cols_o, rows_o = zip(*occ_cells)
            r_idx = np.asarray(rows_o, dtype=np.intp)
            c_idx = np.asarray(cols_o, dtype=np.intp)
            self.log_odds[r_idx, c_idx] = np.clip(
                self.log_odds[r_idx, c_idx] + d_occ,
                self.log_odds_min,
                self.log_odds_max,
            )

    def integrate_tof_packet(self, pkt: ToFPacket, pose_mgr: PoseTransformManager) -> dict[str, Any]:
        """Filter VL53L5CX rays, transform via interpolated 6-DOF pose, update 3D buffer + 2D log-odds grid."""
        self.latest_tof_grid_mm = list(pkt.distances_mm)
        self.latest_tof_status = list(pkt.target_status)

        base_pose, t_world_tof = pose_mgr.get_tof_pose(pkt.t_sensor_s)
        if not base_pose.ok:
            self._record_pose_rejection(base_pose.reason)
            return {"accepted": False, "reason": base_pose.reason, "valid_rays": 0, "grid_hits": 0}

        self.tof_accepted_frames += 1
        self._record_breadcrumb(base_pose)

        rays_lut = get_vl53l5cx_ray_lut(pkt.resolution)
        dist_m = np.asarray(pkt.distances_mm, dtype=np.float64) * 0.001
        statuses = np.asarray(pkt.target_status, dtype=np.int32)

        valid_mask = (
            np.isin(statuses, self.tof_valid_statuses)
            & (dist_m >= self.tof_min_dist_m)
            & (dist_m <= self.tof_max_dist_m)
        )

        valid_indices = np.flatnonzero(valid_mask)
        grid_hits = 0
        if valid_indices.size > 0:
            d_valid = dist_m[valid_indices]
            rays_local = rays_lut[valid_indices]
            pts_tof = rays_local * d_valid[:, None]
            pts_world = t_world_tof.transform_points(pts_tof)
            rays_world = rays_local @ t_world_tof.rotation.T

            st_valid = statuses[valid_indices]
            intensities = np.where(st_valid == 5, 1.0, 0.7).astype(np.float32)
            self._append_points_3d(pts_world, intensities)

            sx, sy, sz = (
                float(t_world_tof.translation[0]),
                float(t_world_tof.translation[1]),
                float(t_world_tof.translation[2]),
            )

            z_world = pts_world[:, 2]
            in_band = (z_world >= self.z_clip_min_m) & (z_world <= self.z_clip_max_m)
            above_band = z_world > self.z_clip_max_m
            # Floor-rejected rays (z_world < z_clip_min_m) are excluded from BOTH occ and free raytracing.
            non_floor_mask = in_band | above_band

            if np.any(non_floor_mask):
                ray_endpoints_xy: list[tuple[float, float, bool]] = []
                min_x = sx
                max_x = sx
                min_y = sy
                max_y = sy

                for i in np.flatnonzero(non_floor_mask):
                    if in_band[i]:
                        ex = float(pts_world[i, 0])
                        ey = float(pts_world[i, 1])
                        ray_endpoints_xy.append((ex, ey, True))
                        grid_hits += 1
                    else:
                        # Above z_clip_max_m: raytrace free only while ray remains inside [z_min, z_max]
                        uz = float(rays_world[i, 2])
                        if sz <= self.z_clip_max_m and uz > 1e-6:
                            s_exit = min(
                                float(d_valid[i]),
                                (self.z_clip_max_m - sz) / uz,
                                self.tof_max_dist_m,
                            )
                            if s_exit < self.resolution:
                                continue
                            ex = sx + float(rays_world[i, 0]) * s_exit
                            ey = sy + float(rays_world[i, 1]) * s_exit
                            ray_endpoints_xy.append((ex, ey, False))
                        else:
                            continue

                    if ex < min_x:
                        min_x = ex
                    if ex > max_x:
                        max_x = ex
                    if ey < min_y:
                        min_y = ey
                    if ey > max_y:
                        max_y = ey

                if ray_endpoints_xy:
                    self._ensure_bounds(min_x, max_x, min_y, max_y)
                    c0, r0 = self.world_to_grid(sx, sy)
                    occ_cells: set[tuple[int, int]] = set()
                    free_cells: set[tuple[int, int]] = set()

                    for ex, ey, is_occ in ray_endpoints_xy:
                        c1, r1 = self.world_to_grid(ex, ey)
                        line = bresenham_line(c0, r0, c1, r1)
                        if is_occ:
                            occ_cells.add((c1, r1))
                            free_cells.update(line[:-1])
                        else:
                            free_cells.update(line)

                    self._apply_log_odds_sets(occ_cells, free_cells)

        us_hits = 0
        if pkt.front_us_mm is not None or pkt.rear_us_mm is not None:
            us_hits = self._integrate_ultrasonic_with_pose(
                base_pose=base_pose,
                front_mm=pkt.front_us_mm,
                rear_mm=pkt.rear_us_mm,
            )

        return {
            "accepted": True,
            "reason": "ok",
            "valid_rays": int(valid_indices.size),
            "grid_hits": grid_hits,
            "us_hits": us_hits,
        }

    def _integrate_ultrasonic_with_pose(
        self,
        base_pose: InterpolatedPose,
        front_mm: Optional[float],
        rear_mm: Optional[float],
    ) -> int:
        if front_mm is not None:
            self.latest_front_us_mm = float(front_mm)
        if rear_mm is not None:
            self.latest_rear_us_mm = float(rear_mm)

        sensor_readings: list[tuple[Transform3D, float]] = []
        if front_mm is not None:
            d_front = float(front_mm) * 0.001
            if self.us_min_dist_m <= d_front <= self.us_max_dist_m:
                sensor_readings.append((self.t_base_us_front, d_front))
        if rear_mm is not None:
            d_rear = float(rear_mm) * 0.001
            if self.us_min_dist_m <= d_rear <= self.us_max_dist_m:
                sensor_readings.append((self.t_base_us_rear, d_rear))

        if not sensor_readings:
            return 0

        cone_angles = (-self.us_cone_half_angle_rad, 0.0, self.us_cone_half_angle_rad)
        total_hits = 0
        for t_base_us, dist_m in sensor_readings:
            t_world_us = base_pose.transform @ t_base_us
            sx, sy, _ = (
                float(t_world_us.translation[0]),
                float(t_world_us.translation[1]),
                float(t_world_us.translation[2]),
            )

            cone_pts_local = np.array(
                [[dist_m * math.cos(a), dist_m * math.sin(a), 0.0] for a in cone_angles],
                dtype=np.float64,
            )
            cone_pts_world = t_world_us.transform_points(cone_pts_local)

            # Z-clip check on ultrasonic hit points (mounted at 5-10 cm height)
            in_band = (cone_pts_world[:, 2] >= self.z_clip_min_m) & (cone_pts_world[:, 2] <= self.z_clip_max_m)
            if not np.any(in_band):
                continue

            min_x = min(sx, float(np.min(cone_pts_world[:, 0])))
            max_x = max(sx, float(np.max(cone_pts_world[:, 0])))
            min_y = min(sy, float(np.min(cone_pts_world[:, 1])))
            max_y = max(sy, float(np.max(cone_pts_world[:, 1])))
            self._ensure_bounds(min_x, max_x, min_y, max_y)

            c0, r0 = self.world_to_grid(sx, sy)
            center_occ: set[tuple[int, int]] = set()
            wing_occ: set[tuple[int, int]] = set()
            free_cells: set[tuple[int, int]] = set()

            for idx, pt in enumerate(cone_pts_world):
                if not in_band[idx]:
                    continue
                c1, r1 = self.world_to_grid(float(pt[0]), float(pt[1]))
                line = bresenham_line(c0, r0, c1, r1)
                if idx == 1:
                    center_occ.add((c1, r1))
                    free_cells.update(line[:-1])
                else:
                    wing_occ.add((c1, r1))
                total_hits += 1

            self._apply_log_odds_sets(center_occ, free_cells)
            if wing_occ - center_occ:
                self._apply_log_odds_sets(wing_occ - center_occ, set(), occ_delta=self.log_odds_occ * 0.55)

        return total_hits

    def integrate_ultrasonic_packet(self, pkt: UltrasonicPacket, pose_mgr: PoseTransformManager) -> dict[str, Any]:
        """Integrate dual front (0 deg) + rear (180 deg) ultrasonic packet into 2D log-odds grid."""
        base_pose = pose_mgr.get_base_pose(pkt.t_sensor_s)
        if not base_pose.ok:
            self._record_pose_rejection(base_pose.reason)
            return {"accepted": False, "reason": base_pose.reason, "us_hits": 0}

        self.us_accepted_frames += 1
        hits = self._integrate_ultrasonic_with_pose(
            base_pose=base_pose,
            front_mm=pkt.front_mm,
            rear_mm=pkt.rear_mm,
        )
        return {"accepted": True, "reason": "ok", "us_hits": hits}

    def apply_virtual_wall(self, stroke: VirtualWallStroke) -> int:
        """Apply draw, erase, or clear stroke onto the virtual wall overlay mask."""
        if stroke.action == "clear":
            self.virtual_wall_mask.fill(False)
            self._virtual_wall_ops.clear()
            return 0

        half_w = 0.5 * float(stroke.width_m)
        min_x = min(stroke.x0_m, stroke.x1_m) - half_w
        max_x = max(stroke.x0_m, stroke.x1_m) + half_w
        min_y = min(stroke.y0_m, stroke.y1_m) - half_w
        max_y = max(stroke.y0_m, stroke.y1_m) + half_w
        self._ensure_bounds(min_x, max_x, min_y, max_y)

        c0, r0 = self.world_to_grid(stroke.x0_m, stroke.y0_m)
        c1, r1 = self.world_to_grid(stroke.x1_m, stroke.y1_m)
        radius_px = max(0, int(round(half_w / self.resolution)))
        val = stroke.action == "draw"

        for c, r in bresenham_line(c0, r0, c1, r1):
            r_lo = max(0, r - radius_px)
            r_hi = min(self.height_px, r + radius_px + 1)
            c_lo = max(0, c - radius_px)
            c_hi = min(self.width_px, c + radius_px + 1)
            if radius_px == 0:
                if 0 <= r < self.height_px and 0 <= c < self.width_px:
                    self.virtual_wall_mask[r, c] = val
            else:
                yy, xx = np.ogrid[r_lo:r_hi, c_lo:c_hi]
                disk = (xx - c) * (xx - c) + (yy - r) * (yy - r) <= radius_px * radius_px
                self.virtual_wall_mask[r_lo:r_hi, c_lo:c_hi][disk] = val

        self._virtual_wall_ops.append(stroke)
        return self.virtual_wall_count

    @property
    def virtual_wall_count(self) -> int:
        return int(np.count_nonzero(self.virtual_wall_mask))

    def get_probabilities(self) -> np.ndarray:
        """Convert log-odds grid to occupancy probabilities in [0, 1]."""
        return 1.0 / (1.0 + np.exp(-self.log_odds.astype(np.float64)))

    def get_trinary_grid(self, include_virtual_walls: bool = True) -> np.ndarray:
        """Return internal (row 0 = y_min) uint8 trinary grid: 254=free, 0=occupied, 205=unknown."""
        probs = self.get_probabilities()
        trinary = np.full(self.log_odds.shape, 205, dtype=np.uint8)
        trinary[probs < self.free_thresh] = 254
        trinary[probs > self.occupied_thresh] = 0
        if include_virtual_walls and np.any(self.virtual_wall_mask):
            trinary[self.virtual_wall_mask] = 0
        return trinary

    def get_map_stats(self, include_virtual_walls: bool = True) -> dict[str, int]:
        trinary = self.get_trinary_grid(include_virtual_walls=include_virtual_walls)
        return {
            "occupied": int(np.count_nonzero(trinary == 0)),
            "free": int(np.count_nonzero(trinary == 254)),
            "unknown": int(np.count_nonzero(trinary == 205)),
            "virtual_wall_cells": self.virtual_wall_count,
        }
