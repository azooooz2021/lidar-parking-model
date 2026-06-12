"""Mesh primitives and surface sampling for the lot simulator."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def box_surface_points(
    cx: float,
    cy: float,
    cz: float,
    length: float,
    width: float,
    height: float,
    yaw: float,
    n_points: int,
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    """Sample points uniformly on the visible surfaces of a box obstacle.

    The box sits on the ground (z=0); cz is the half-height centre.
    Returns (n_points, 3) float32 array in world coordinates.
    """
    l2, w2, h2 = length / 2, width / 2, height / 2

    # 6 faces: (axis, sign, u_axis, v_axis, u_range, v_range)
    faces = [
        # top
        (2, 1, 0, 1, (-l2, l2), (-w2, w2)),
        # front / back (along length)
        (0, 1, 1, 2, (-w2, w2), (-h2, h2)),
        (0, -1, 1, 2, (-w2, w2), (-h2, h2)),
        # sides (along width)
        (1, 1, 0, 2, (-l2, l2), (-h2, h2)),
        (1, -1, 0, 2, (-l2, l2), (-h2, h2)),
    ]

    pts_list = []
    per_face = max(1, n_points // len(faces))

    for axis, sign, ua, va, u_rng, v_rng in faces:
        u = rng.uniform(u_rng[0], u_rng[1], per_face)
        v = rng.uniform(v_rng[0], v_rng[1], per_face)
        local = np.zeros((per_face, 3), dtype=np.float32)
        fixed_val = sign * [l2, w2, h2][axis]
        local[:, axis] = fixed_val
        local[:, ua] = u
        local[:, va] = v

        # rotate around Z by yaw
        c, s = np.cos(yaw), np.sin(yaw)
        rotated = np.stack(
            [
                c * local[:, 0] - s * local[:, 1],
                s * local[:, 0] + c * local[:, 1],
                local[:, 2],
            ],
            axis=1,
        )
        rotated[:, 0] += cx
        rotated[:, 1] += cy
        rotated[:, 2] += cz
        pts_list.append(rotated)

    return np.concatenate(pts_list, axis=0).astype(np.float32)


def cylinder_surface_points(
    cx: float,
    cy: float,
    height: float,
    radius: float,
    n_points: int,
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    """Sample points on the lateral surface of a vertical cylinder (pedestrian)."""
    theta = rng.uniform(0, 2 * np.pi, n_points)
    z = rng.uniform(0.0, height, n_points)
    x = cx + radius * np.cos(theta)
    y = cy + radius * np.sin(theta)
    return np.stack([x, y, z], axis=1).astype(np.float32)


def ground_plane_points(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    n_points: int,
    rng: np.random.Generator,
    z_noise_std: float = 0.01,
) -> NDArray[np.float32]:
    """Sample points on the ground plane with tiny Z noise."""
    x = rng.uniform(x_min, x_max, n_points)
    y = rng.uniform(y_min, y_max, n_points)
    z = rng.normal(0.0, z_noise_std, n_points).astype(np.float32)
    return np.stack([x, y, z], axis=1).astype(np.float32)
