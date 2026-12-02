"""Nav2 trinary PGM + YAML exporter, 3D PLY point cloud writer, and 2WD/Mecanum costmap overlays."""

from __future__ import annotations

import math
from pathlib import Path
import re
import struct
from typing import Any, Literal, Optional

import numpy as np
import yaml

from contracts.schemas import (
    DEFAULT_MAP_RESOLUTION_M,
    MapExportRequest,
    MapExportResult,
    validate_map_resolution,
)
from mapper.grid_engine import OccupancyGridEngine

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "rover_profiles.yaml"
DEFAULT_EXPORTS_DIR = Path(__file__).resolve().parent.parent / "exports"


def _sanitize_map_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    cleaned = cleaned.strip("._")
    return cleaned or "room_map"


def write_nav2_pgm(pgm_path: Path, trinary_internal: np.ndarray) -> None:
    """Write Nav2 P5 binary PGM with Y-axis flipped (row 0 = y_max world, bottom row = y_min)."""
    if trinary_internal.ndim != 2:
        raise ValueError(f"Expected 2D grid, got shape {trinary_internal.shape}")
    height_px, width_px = trinary_internal.shape
    flipped = np.ascontiguousarray(np.flipud(trinary_internal), dtype=np.uint8)
    header = f"P5\n{width_px} {height_px}\n255\n".encode("ascii")
    pgm_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pgm_path, "wb") as fh:
        fh.write(header)
        fh.write(flipped.tobytes())


def write_nav2_yaml(
    yaml_path: Path,
    image_filename: str,
    resolution: float,
    origin_x_m: float,
    origin_y_m: float,
    occupied_thresh: float = 0.65,
    free_thresh: float = 0.196,
) -> None:
    """Write Nav2 map_server YAML metadata."""
    payload = {
        "image": image_filename,
        "mode": "trinary",
        "resolution": round(float(resolution), 6),
        "origin": [round(float(origin_x_m), 6), round(float(origin_y_m), 6), 0.0],
        "negate": 0,
        "occupied_thresh": float(occupied_thresh),
        "free_thresh": float(free_thresh),
    }
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)


def write_ply(
    ply_path: Path,
    points_xyzi: np.ndarray,
    ply_format: Literal["ascii", "binary_little_endian"] = "ascii",
) -> int:
    """Write 3D point cloud (x, y, z, intensity) in ASCII or binary_little_endian PLY format."""
    pts = np.asarray(points_xyzi, dtype=np.float32)
    if pts.size == 0:
        pts = np.empty((0, 4), dtype=np.float32)
    elif pts.ndim != 2 or pts.shape[1] != 4:
        raise ValueError(f"Expected (N, 4) points array, got shape {pts.shape}")

    count = int(pts.shape[0])
    ply_path.parent.mkdir(parents=True, exist_ok=True)
    header_lines = [
        "ply",
        f"format {ply_format} 1.0",
        f"element vertex {count}",
        "property float x",
        "property float y",
        "property float z",
        "property float intensity",
        "end_header",
    ]
    header = ("\n".join(header_lines) + "\n").encode("ascii")

    if ply_format == "binary_little_endian":
        pts_le = np.ascontiguousarray(pts, dtype="<f4")
        with open(ply_path, "wb") as fh:
            fh.write(header)
            if count > 0:
                fh.write(pts_le.tobytes())
    else:
        with open(ply_path, "wb") as fh:
            fh.write(header)
            if count > 0:
                np.savetxt(fh, pts, fmt="%.5f %.5f %.5f %.4f")
    return count


def _load_profiles_cfg(config_path: Optional[Path] = None) -> dict[str, Any]:
    path = config_path or DEFAULT_CONFIG_PATH
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    return {}


def build_2wd_costmap_overlay(config_path: Optional[Path] = None) -> dict[str, Any]:
    """Build Nav2 2WD differential costmap overlay (generous inflation + < 1.5*L dead-end guard)."""
    cfg = _load_profiles_cfg(config_path)
    rover = cfg.get("rovers", {}).get("2wd", {})
    length_m = float(rover.get("length_m", 0.21))
    width_m = float(rover.get("width_m", 0.17))
    half_diag_m = float(rover.get("half_diagonal_m", 0.135))
    footprint = rover.get(
        "footprint",
        [[0.105, 0.085], [0.105, -0.085], [-0.105, -0.085], [-0.105, 0.085]],
    )
    overlay_cfg = rover.get("costmap_overlay", {})
    robot_radius_m = float(overlay_cfg.get("robot_radius_m", 0.145))
    inflation_radius_m = float(overlay_cfg.get("inflation_radius_m", 0.28))
    cost_scaling = float(overlay_cfg.get("cost_scaling_factor", 3.0))
    dead_end_min_width_m = float(
        overlay_cfg.get("dead_end_pocket_min_width_m", round(1.5 * length_m, 4))
    )

    return {
        "rover_profile": "2wd",
        "holonomic": False,
        "dimensions": {
            "length_m": length_m,
            "width_m": width_m,
            "half_diagonal_m": half_diag_m,
        },
        "footprint": footprint,
        "robot_radius": robot_radius_m,
        "narrow_corridor_guard": {
            "dead_end_pocket_min_width_m": dead_end_min_width_m,
            "rover_length_multiplier": 1.5,
            "reject_pockets_narrower_than_m": dead_end_min_width_m,
        },
        "global_costmap": {
            "global_costmap": {
                "ros__parameters": {
                    "footprint": str(footprint),
                    "robot_radius": robot_radius_m,
                    "plugins": ["static_layer", "obstacle_layer", "inflation_layer"],
                    "inflation_layer": {
                        "plugin": "nav2_costmap_2d::InflationLayer",
                        "enabled": True,
                        "inflation_radius": inflation_radius_m,
                        "cost_scaling_factor": cost_scaling,
                    },
                }
            }
        },
        "local_costmap": {
            "local_costmap": {
                "ros__parameters": {
                    "footprint": str(footprint),
                    "robot_radius": robot_radius_m,
                    "inflation_layer": {
                        "plugin": "nav2_costmap_2d::InflationLayer",
                        "enabled": True,
                        "inflation_radius": inflation_radius_m,
                        "cost_scaling_factor": cost_scaling,
                    },
                }
            }
        },
    }


def build_mecanum_costmap_overlay(config_path: Optional[Path] = None) -> dict[str, Any]:
    """Build Nav2 Mecanum holonomic costmap overlay (half_diagonal + 0.03m inflation)."""
    cfg = _load_profiles_cfg(config_path)
    rover = cfg.get("rovers", {}).get("mecanum", {})
    length_m = float(rover.get("length_m", 0.26))
    width_m = float(rover.get("width_m", 0.22))
    half_diag_m = float(rover.get("half_diagonal_m", 0.170))
    footprint = rover.get(
        "footprint",
        [[0.13, 0.11], [0.13, -0.11], [-0.13, -0.11], [-0.13, 0.11]],
    )
    overlay_cfg = rover.get("costmap_overlay", {})
    robot_radius_m = float(overlay_cfg.get("robot_radius_m", half_diag_m))
    inflation_radius_m = float(overlay_cfg.get("inflation_radius_m", round(half_diag_m + 0.03, 4)))
    cost_scaling = float(overlay_cfg.get("cost_scaling_factor", 4.5))
    max_vel_y_mps = float(overlay_cfg.get("max_vel_y_mps", 0.45))

    return {
        "rover_profile": "mecanum",
        "holonomic": True,
        "dimensions": {
            "length_m": length_m,
            "width_m": width_m,
            "half_diagonal_m": half_diag_m,
        },
        "footprint": footprint,
        "robot_radius": robot_radius_m,
        "holonomic_clearance": {
            "half_diagonal_m": half_diag_m,
            "clearance_margin_m": 0.03,
            "inflation_radius_m": inflation_radius_m,
            "max_vel_y_mps": max_vel_y_mps,
        },
        "global_costmap": {
            "global_costmap": {
                "ros__parameters": {
                    "footprint": str(footprint),
                    "robot_radius": robot_radius_m,
                    "plugins": ["static_layer", "obstacle_layer", "inflation_layer"],
                    "inflation_layer": {
                        "plugin": "nav2_costmap_2d::InflationLayer",
                        "enabled": True,
                        "inflation_radius": inflation_radius_m,
                        "cost_scaling_factor": cost_scaling,
                    },
                }
            }
        },
        "local_costmap": {
            "local_costmap": {
                "ros__parameters": {
                    "footprint": str(footprint),
                    "robot_radius": robot_radius_m,
                    "inflation_layer": {
                        "plugin": "nav2_costmap_2d::InflationLayer",
                        "enabled": True,
                        "inflation_radius": inflation_radius_m,
                        "cost_scaling_factor": cost_scaling,
                    },
                }
            }
        },
    }


def write_costmap_overlays(
    output_dir: Path,
    rover_profile: Literal["2wd", "mecanum", "both"] = "both",
    config_path: Optional[Path] = None,
) -> tuple[Optional[Path], Optional[Path]]:
    """Write 2wd_costmap_overlay.yaml and/or mecanum_costmap_overlay.yaml into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path_2wd: Optional[Path] = None
    path_mec: Optional[Path] = None

    if rover_profile in ("2wd", "both"):
        path_2wd = output_dir / "2wd_costmap_overlay.yaml"
        with open(path_2wd, "w", encoding="utf-8") as fh:
            yaml.safe_dump(build_2wd_costmap_overlay(config_path), fh, sort_keys=False)

    if rover_profile in ("mecanum", "both"):
        path_mec = output_dir / "mecanum_costmap_overlay.yaml"
        with open(path_mec, "w", encoding="utf-8") as fh:
            yaml.safe_dump(build_mecanum_costmap_overlay(config_path), fh, sort_keys=False)

    return path_2wd, path_mec


def _resample_trinary_grid(
    grid_engine: OccupancyGridEngine,
    target_resolution: float,
    include_virtual_walls: bool,
) -> np.ndarray:
    """Nearest-cell resampling when target_resolution != grid_engine.resolution."""
    src = grid_engine.get_trinary_grid(include_virtual_walls=include_virtual_walls)
    if math.isclose(target_resolution, grid_engine.resolution, rel_tol=1e-6, abs_tol=1e-9):
        return src
    src_h, src_w = src.shape
    scale = grid_engine.resolution / target_resolution
    dst_h = max(1, int(round(src_h * scale)))
    dst_w = max(1, int(round(src_w * scale)))
    r_idx = np.clip((np.arange(dst_h) / scale).astype(np.intp), 0, src_h - 1)
    c_idx = np.clip((np.arange(dst_w) / scale).astype(np.intp), 0, src_w - 1)
    return src[np.ix_(r_idx, c_idx)]


class MapExporter:
    """Exports Nav2 trinary .pgm + .yaml, 3D .ply point cloud, and rover costmap overlays."""

    def __init__(
        self,
        exports_dir: str | Path = DEFAULT_EXPORTS_DIR,
        config_path: Optional[str | Path] = None,
    ) -> None:
        self.exports_dir = Path(exports_dir)
        self.config_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH

    def export(
        self,
        grid_engine: OccupancyGridEngine,
        request: Optional[MapExportRequest] = None,
        ply_format: Literal["ascii", "binary_little_endian"] = "ascii",
    ) -> MapExportResult:
        req = request or MapExportRequest()
        res = validate_map_resolution(req.resolution)
        safe_name = _sanitize_map_name(req.map_name)
        self.exports_dir.mkdir(parents=True, exist_ok=True)

        trinary = _resample_trinary_grid(
            grid_engine=grid_engine,
            target_resolution=res,
            include_virtual_walls=req.include_virtual_walls,
        )
        height_px, width_px = int(trinary.shape[0]), int(trinary.shape[1])

        pgm_filename = f"{safe_name}.pgm"
        pgm_path = self.exports_dir / pgm_filename
        yaml_path = self.exports_dir / f"{safe_name}.yaml"

        write_nav2_pgm(pgm_path, trinary)
        write_nav2_yaml(
            yaml_path=yaml_path,
            image_filename=pgm_filename,
            resolution=res,
            origin_x_m=grid_engine.origin_x_m,
            origin_y_m=grid_engine.origin_y_m,
            occupied_thresh=grid_engine.occupied_thresh,
            free_thresh=grid_engine.free_thresh,
        )

        ply_path: Optional[Path] = None
        point_count = grid_engine.point_count_3d
        if req.export_ply:
            ply_path = self.exports_dir / f"{safe_name}.ply"
            point_count = write_ply(ply_path, grid_engine.get_points_3d(), ply_format=ply_format)

        ov_2wd, ov_mec = write_costmap_overlays(
            output_dir=self.exports_dir,
            rover_profile=req.rover_profile,
            config_path=self.config_path,
        )

        return MapExportResult(
            ok=True,
            map_name=safe_name,
            resolution=res,
            pgm_path=str(pgm_path),
            yaml_path=str(yaml_path),
            ply_path=str(ply_path) if ply_path is not None else None,
            overlay_2wd_path=str(ov_2wd) if ov_2wd is not None else None,
            overlay_mecanum_path=str(ov_mec) if ov_mec is not None else None,
            width_px=width_px,
            height_px=height_px,
            origin=[round(grid_engine.origin_x_m, 6), round(grid_engine.origin_y_m, 6), 0.0],
            occupied_cells=int(np.count_nonzero(trinary == 0)),
            free_cells=int(np.count_nonzero(trinary == 254)),
            unknown_cells=int(np.count_nonzero(trinary == 205)),
            point_count_3d=point_count,
        )
