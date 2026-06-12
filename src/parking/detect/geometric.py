"""Geometric baseline occupancy detector.

Pipeline:
  1. RANSAC ground-plane removal
  2. Height-above-ground filtering (keep points that could be vehicles)
  3. Point-in-polygon assignment to the 52 bay polygons
  4. Per-bay occupancy decision: point count + DBSCAN cluster height check
  5. Temporal smoothing with hysteresis state machine
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import DBSCAN

from parking.config import LotConfig


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

class OccupancyState(str, Enum):
    OCCUPIED = "occupied"
    FREE = "free"
    UNCERTAIN = "uncertain"


@dataclass
class BayObservation:
    bay_id: str
    state: OccupancyState
    confidence: float      # 0–1
    timestamp: float
    point_count: int


# ---------------------------------------------------------------------------
# RANSAC ground-plane fitting
# ---------------------------------------------------------------------------

def fit_ground_plane_ransac(
    points: NDArray[np.float32],
    n_iter: int = 100,
    inlier_threshold: float = 0.15,
    min_inliers: int = 100,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.float32], float]:
    """Fit ax + by + cz + d = 0 to the dominant ground plane.

    Samples candidate triplets from the lowest-z 20% of the cloud so that
    car surfaces (which outnumber ground points in a full lot) do not
    bias RANSAC toward fitting vehicle rooftops.

    Returns (normal [a,b,c], d) where normal·p + d = 0; normal is upward.
    Falls back to z=0 if fitting fails.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    if len(points) < 3:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.0

    # Restrict triplet sampling to the lowest-height candidates
    z_thresh = float(np.percentile(points[:, 2], 20))
    candidate_mask = points[:, 2] <= z_thresh
    candidates = points[candidate_mask]
    if len(candidates) < 3:
        candidates = points

    best_normal = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    best_d = 0.0
    best_inliers = 0

    for _ in range(n_iter):
        idx = rng.choice(len(candidates), 3, replace=False)
        p1, p2, p3 = candidates[idx]
        v1, v2 = p2 - p1, p3 - p1
        normal = np.cross(v1, v2).astype(np.float32)
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            continue
        normal /= norm
        if normal[2] < 0:
            normal = -normal
        d = -float(normal @ p1)

        dist = np.abs(points @ normal + d)
        n_inliers = int((dist < inlier_threshold).sum())
        if n_inliers > best_inliers:
            best_inliers = n_inliers
            best_normal = normal
            best_d = d

    return best_normal, best_d


def remove_ground(
    points: NDArray[np.float32],
    normal: NDArray[np.float32],
    d: float,
    min_height: float = 0.15,
    max_height: float = 3.5,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Return (above_ground, ground_points) split.

    height = distance above the fitted plane.
    """
    heights = points @ normal + d
    above = (heights >= min_height) & (heights <= max_height)
    return points[above], points[~above]


# ---------------------------------------------------------------------------
# Point-in-polygon (ray casting, vectorised over bays)
# ---------------------------------------------------------------------------

def _point_in_polygon_batch(
    px: NDArray[np.float32],
    py: NDArray[np.float32],
    poly_xs: NDArray[np.float32],
    poly_ys: NDArray[np.float32],
) -> NDArray[np.bool_]:
    """Vectorised point-in-convex-polygon test via ray casting.

    poly_xs/ys: (4,) arrays of the corner coordinates.
    Returns bool array of shape (N,).
    """
    n_verts = len(poly_xs)
    inside = np.zeros(len(px), dtype=bool)
    j = n_verts - 1
    for i in range(n_verts):
        xi, yi = poly_xs[i], poly_ys[i]
        xj, yj = poly_xs[j], poly_ys[j]
        cond = ((yi > py) != (yj > py)) & (
            px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi
        )
        inside ^= cond
        j = i
    return inside


def assign_points_to_bays(
    points: NDArray[np.float32],
    bay_polygons: dict[str, list[tuple[float, float]]],
) -> dict[str, NDArray[np.float32]]:
    """Return dict bay_id -> (M, 3) array of points inside each bay."""
    px = points[:, 0]
    py = points[:, 1]
    result: dict[str, NDArray[np.float32]] = {}
    for bay_id, poly in bay_polygons.items():
        poly_arr = np.array(poly, dtype=np.float32)
        mask = _point_in_polygon_batch(px, py, poly_arr[:, 0], poly_arr[:, 1])
        result[bay_id] = points[mask]
    return result


# ---------------------------------------------------------------------------
# Per-bay occupancy decision
# ---------------------------------------------------------------------------

def _decide_bay(
    bay_pts: NDArray[np.float32],
    min_points: int,
    cluster_eps: float,
    min_cluster_points: int,
    min_cluster_height: float,
) -> tuple[OccupancyState, float]:
    """Return (state, confidence) for a single bay.

    Uses point count as primary signal; DBSCAN clusters confirm the
    presence of a tall-enough object (not just road debris).
    """
    n = len(bay_pts)
    if n < min_points:
        # very few points — almost certainly free
        conf = max(0.0, 1.0 - n / max(min_points, 1))
        return OccupancyState.FREE, conf

    # Run DBSCAN on XY
    if n > 1:
        labels = DBSCAN(eps=cluster_eps, min_samples=min_cluster_points).fit_predict(
            bay_pts[:, :2]
        )
    else:
        labels = np.array([-1])

    valid_clusters = 0
    for lbl in set(labels):
        if lbl == -1:
            continue
        cluster_pts = bay_pts[labels == lbl]
        cluster_height = float(cluster_pts[:, 2].max() - cluster_pts[:, 2].min())
        if cluster_height >= min_cluster_height:
            valid_clusters += 1

    if valid_clusters == 0:
        # points exist but no tall cluster — debris
        return OccupancyState.FREE, 0.6

    # confidence increases with point count above threshold
    conf = min(1.0, 0.7 + (n - min_points) * 0.01)
    return OccupancyState.OCCUPIED, conf


# ---------------------------------------------------------------------------
# Temporal smoothing state machine
# ---------------------------------------------------------------------------

@dataclass
class _BayState:
    state: OccupancyState = OccupancyState.FREE
    pending_state: OccupancyState = OccupancyState.FREE
    pending_count: int = 0


class TemporalSmoother:
    """Hysteresis filter: a bay flips only after N consistent observations."""

    def __init__(self, n_frames: int = 3) -> None:
        self.n_frames = n_frames
        self._states: dict[str, _BayState] = {}

    def update(
        self, observations: dict[str, tuple[OccupancyState, float]]
    ) -> dict[str, OccupancyState]:
        smoothed: dict[str, OccupancyState] = {}
        for bay_id, (raw_state, _conf) in observations.items():
            if bay_id not in self._states:
                self._states[bay_id] = _BayState(state=raw_state)

            s = self._states[bay_id]
            if raw_state == s.state:
                # consistent with current confirmed state
                s.pending_count = 0
                s.pending_state = raw_state
            else:
                if raw_state == s.pending_state:
                    s.pending_count += 1
                else:
                    s.pending_state = raw_state
                    s.pending_count = 1

                if s.pending_count >= self.n_frames:
                    s.state = s.pending_state
                    s.pending_count = 0

            smoothed[bay_id] = s.state
        return smoothed


# ---------------------------------------------------------------------------
# Top-level detector
# ---------------------------------------------------------------------------

class GeometricDetector:
    """Full geometric occupancy detection pipeline."""

    def __init__(self, cfg: LotConfig) -> None:
        self.cfg = cfg
        self._bay_polygons = cfg.all_bay_polygons()
        det = cfg.detector
        self._min_pts: int = det["min_points_occupied"]
        self._cluster_eps: float = det["cluster_eps"]
        self._min_cluster_pts: int = det["min_cluster_points"]
        self._min_cluster_h: float = det["min_cluster_height"]
        self._ground_z_tol: float = det["ground_z_tolerance"]
        self._smoother = TemporalSmoother(n_frames=det["smoothing_n_frames"])
        self._rng = np.random.default_rng(0)

    def process(
        self, points: NDArray[np.float32], timestamp: float | None = None
    ) -> list[BayObservation]:
        """Process one point cloud frame; return per-bay observations."""
        if timestamp is None:
            timestamp = time.time()

        if len(points) == 0:
            return self._all_free(timestamp)

        # 1. Fit ground plane
        normal, d = fit_ground_plane_ransac(points, rng=self._rng)

        # 2. Remove ground, keep vehicle-height points
        above_ground, _ = remove_ground(
            points, normal, d,
            min_height=self._ground_z_tol,
            max_height=3.5,
        )

        # 3. Assign to bays
        bay_pts = assign_points_to_bays(above_ground, self._bay_polygons)

        # 4. Per-bay decision
        raw_obs: dict[str, tuple[OccupancyState, float]] = {}
        for bay_id, pts in bay_pts.items():
            state, conf = _decide_bay(
                pts, self._min_pts, self._cluster_eps,
                self._min_cluster_pts, self._min_cluster_h,
            )
            raw_obs[bay_id] = (state, conf)

        # 5. Temporal smoothing
        smoothed = self._smoother.update(raw_obs)

        return [
            BayObservation(
                bay_id=bay_id,
                state=smoothed[bay_id],
                confidence=raw_obs[bay_id][1],
                timestamp=timestamp,
                point_count=len(bay_pts.get(bay_id, [])),
            )
            for bay_id in self._bay_polygons
        ]

    def _all_free(self, timestamp: float) -> list[BayObservation]:
        return [
            BayObservation(bay_id=b, state=OccupancyState.FREE,
                           confidence=1.0, timestamp=timestamp, point_count=0)
            for b in self._bay_polygons
        ]
