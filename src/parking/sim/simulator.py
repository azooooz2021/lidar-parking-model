"""Core lot simulator: generates synthetic frames with ground-truth labels."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from parking.config import LotConfig, SensorConfig
from parking.sim.geometry import (
    box_surface_points,
    cylinder_surface_points,
    ground_plane_points,
)
from parking.sim.sensor import apply_dust_degradation, sensor_visibility_filter

# Points sampled per car surface (shared across all sensors)
_CAR_SURFACE_POINTS = 300
_GROUND_POINTS_PER_SENSOR = 800
_PEDESTRIAN_POINTS = 80


def _sample_car(
    bay_poly: list[tuple[float, float]],
    cfg: dict,
    rng: np.random.Generator,
    bad_parking: bool = False,
) -> tuple[NDArray[np.float32], float, float, float, float, float, float]:
    """Return surface points and car parameters for one bay."""
    xs = [p[0] for p in bay_poly]
    ys = [p[1] for p in bay_poly]
    bay_cx = (min(xs) + max(xs)) / 2
    bay_cy = (min(ys) + max(ys)) / 2

    length = float(rng.normal(cfg["length_mean"], cfg["length_std"]))
    width = float(rng.normal(cfg["width_mean"], cfg["width_std"]))
    height = float(rng.normal(cfg["height_mean"], cfg["height_std"]))
    length = max(3.5, min(5.5, length))
    width = max(1.5, min(2.3, width))
    height = max(1.0, min(2.2, height))

    jitter = cfg["position_jitter"]
    cx = bay_cx + float(rng.uniform(-jitter, jitter))
    cy = bay_cy + float(rng.uniform(-jitter, jitter))
    if bad_parking:
        # shift car to straddle the bay boundary
        cx += float(rng.choice([-1, 1])) * (max(xs) - min(xs)) * 0.45

    # Park nose-in: car length (4.4m) aligns with bay depth (Y axis).
    # π/2 rotates the local length-X axis onto world-Y.
    yaw = float(np.pi / 2 + rng.uniform(-0.1, 0.1))
    cz = height / 2  # centre height

    pts = box_surface_points(cx, cy, cz, length, width, height, yaw, _CAR_SURFACE_POINTS, rng)
    return pts, cx, cy, cz, length, width, height


class LotFrame:
    """One simulated frame: merged point cloud + ground-truth occupancy."""

    def __init__(
        self,
        points: NDArray[np.float32],
        labels: dict[str, bool],
        timestamp: float,
        dust_level: float,
    ) -> None:
        self.points = points          # (N, 3) float32
        self.labels = labels          # bay_id -> True (occupied) / False (free)
        self.timestamp = timestamp
        self.dust_level = dust_level


class LotSimulator:
    def __init__(self, cfg: LotConfig, seed: int = 42) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self._bays = cfg.all_bay_polygons()
        self._bay_ids = list(self._bays.keys())

    # ------------------------------------------------------------------
    def generate_frame(
        self,
        dust_level: float = 0.0,
        timestamp: float = 0.0,
        occupancy_prob: float = 0.6,
        labels: dict[str, bool] | None = None,
    ) -> LotFrame:
        """Generate one merged frame.

        Args:
            dust_level: 0 = clear, 1 = severe sandstorm.
            timestamp: seconds since epoch.
            occupancy_prob: prior probability each bay is occupied.
            labels: fixed bay_id -> occupied mapping; when given, overrides
                the random occupancy roll (used for persistent-lot streaming).
        """
        rng = self.rng
        cfg = self.cfg
        noise_cfg = cfg.noise
        car_cfg = cfg.cars

        # --- decide which bays are occupied ---
        if labels is not None:
            occupied = {bay_id: bool(labels.get(bay_id, False)) for bay_id in self._bay_ids}
        else:
            occupied = {
                bay_id: bool(rng.random() < occupancy_prob) for bay_id in self._bay_ids
            }

        all_pts: list[NDArray[np.float32]] = []

        # --- ground plane ---
        x_min = 0.0
        x_max = cfg.row_length
        y_min = -(cfg.aisle_width / 2 + cfg.bay_depth + 2)
        y_max = cfg.aisle_width / 2 + cfg.bay_depth + 2
        gnd = ground_plane_points(x_min, x_max, y_min, y_max, 2000, rng)
        all_pts.append(gnd)

        # --- cars ---
        car_pts_map: dict[str, NDArray[np.float32]] = {}
        for bay_id, is_occ in occupied.items():
            if not is_occ:
                continue
            bad = bool(rng.random() < car_cfg["bad_parking_prob"])
            pts, *_ = _sample_car(self._bays[bay_id], car_cfg, rng, bad_parking=bad)
            car_pts_map[bay_id] = pts
            all_pts.append(pts)

        # --- pedestrians ---
        n_peds = int(rng.integers(0, cfg.pedestrians["max_per_frame"] + 1))
        for _ in range(n_peds):
            # place in the aisle
            px = float(rng.uniform(0, cfg.row_length))
            py = float(rng.uniform(-cfg.aisle_width / 2, cfg.aisle_width / 2))
            ph = float(rng.normal(cfg.pedestrians["height_mean"], cfg.pedestrians["height_std"]))
            pr = cfg.pedestrians["radius"]
            ped_pts = cylinder_surface_points(px, py, ph, pr, _PEDESTRIAN_POINTS, rng)
            all_pts.append(ped_pts)

        # --- merge, then apply per-sensor visibility + degradation ---
        world_pts = np.concatenate(all_pts, axis=0)  # (N, 3)

        sensor_clouds: list[NDArray[np.float32]] = []
        for sensor in cfg.sensors:
            visible = sensor_visibility_filter(world_pts, sensor)
            degraded = apply_dust_degradation(visible, sensor, dust_level, rng, noise_cfg)
            sensor_clouds.append(degraded)

        merged = np.concatenate(sensor_clouds, axis=0) if sensor_clouds else np.zeros((0, 3), np.float32)

        return LotFrame(
            points=merged,
            labels=occupied,
            timestamp=timestamp,
            dust_level=dust_level,
        )
