"""Sensor model: visibility filtering and dust degradation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from parking.config import SensorConfig


def apply_dust_degradation(
    points: NDArray[np.float32],
    sensor: SensorConfig,
    dust_level: float,
    rng: np.random.Generator,
    noise_cfg: dict,
) -> NDArray[np.float32]:
    """Apply range noise and point dropout scaled by dust_level ∈ [0, 1].

    Also clips points beyond the dust-reduced max range.
    Returns a filtered (M, 3) array.
    """
    if len(points) == 0:
        return points

    # interpolate noise parameters
    t = np.clip(dust_level, 0.0, 1.0)
    range_noise_std = (
        noise_cfg["range_noise_std_clear"] * (1 - t)
        + noise_cfg["range_noise_std_storm"] * t
    )
    dropout_rate = (
        noise_cfg["dropout_rate_clear"] * (1 - t)
        + noise_cfg["dropout_rate_storm"] * t
    )
    max_range = (
        noise_cfg["max_range_clear"] * (1 - t)
        + noise_cfg["max_range_storm"] * t
    )

    # range noise along radial direction from sensor
    spos = np.array([sensor.x, sensor.y, sensor.z], dtype=np.float32)
    delta = points - spos
    ranges = np.linalg.norm(delta, axis=1, keepdims=True)
    safe_ranges = np.where(ranges > 1e-6, ranges, 1e-6)
    direction = delta / safe_ranges
    noise = rng.normal(0.0, range_noise_std, len(points)).astype(np.float32)
    points = points + direction * noise[:, None]

    # max range filter
    new_ranges = np.linalg.norm(points - spos, axis=1)
    points = points[new_ranges <= max_range]

    # random dropout
    if len(points) > 0 and dropout_rate > 0:
        keep = rng.random(len(points)) >= dropout_rate
        points = points[keep]

    return points


def sensor_visibility_filter(
    points: NDArray[np.float32],
    sensor: SensorConfig,
) -> NDArray[np.float32]:
    """Keep only points within the sensor's range and horizontal FOV.

    For a downward-facing pole-mounted sensor the vertical coverage angle
    depends strongly on height vs. bay distance, so we omit the vertical
    clip here and rely on the range limit instead.  Horizontal FOV is
    applied symmetrically around the aisle axis (the sensor sees both rows).
    """
    if len(points) == 0:
        return points

    spos = np.array([sensor.x, sensor.y, sensor.z], dtype=np.float32)
    delta = points - spos
    ranges = np.linalg.norm(delta, axis=1)

    # range filter
    mask = ranges <= sensor.range_m

    # horizontal FOV: angle in XY plane from the sensor's X-axis heading
    horiz_angle = np.degrees(np.arctan2(delta[:, 1], np.abs(delta[:, 0]) + 1e-9))
    half_h = sensor.fov_h_deg / 2
    mask &= np.abs(horiz_angle) <= half_h

    return points[mask]
