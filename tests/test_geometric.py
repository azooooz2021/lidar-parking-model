"""Tests for the geometric detector (Phase 2)."""

import numpy as np
import pytest

from parking.config import load_config
from parking.detect.geometric import (
    GeometricDetector,
    OccupancyState,
    assign_points_to_bays,
    fit_ground_plane_ransac,
    remove_ground,
)
from parking.sim.simulator import LotSimulator


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def detector(cfg):
    return GeometricDetector(cfg)


# --- unit tests for sub-components ---

def test_ransac_flat_ground():
    """RANSAC should recover z=0 plane from noisy flat cloud."""
    rng = np.random.default_rng(5)
    pts = np.zeros((500, 3), dtype=np.float32)
    pts[:, 0] = rng.uniform(0, 70, 500)
    pts[:, 1] = rng.uniform(-10, 10, 500)
    pts[:, 2] = rng.normal(0, 0.02, 500)
    normal, d = fit_ground_plane_ransac(pts, rng=rng)
    assert abs(d) < 0.1, "d should be near 0 for z=0 plane"
    assert abs(normal[2]) > 0.9, "Normal should point mostly upward"


def test_remove_ground_split():
    rng = np.random.default_rng(0)
    ground = np.zeros((200, 3), dtype=np.float32)
    ground[:, 0] = rng.uniform(0, 70, 200)
    ground[:, 1] = rng.uniform(-10, 10, 200)
    vehicle_z = 0.5 + rng.uniform(0, 1.0, 200)
    vehicles = ground.copy()
    vehicles[:, 2] = vehicle_z
    pts = np.concatenate([ground, vehicles])

    normal = np.array([0, 0, 1], dtype=np.float32)
    above, below = remove_ground(pts, normal, 0.0, min_height=0.15)
    # All vehicle points should be above, most ground points below
    assert len(above) >= 150


def test_point_in_polygon_assignment(cfg):
    bays = cfg.all_bay_polygons()
    # Place one point in the centre of A00
    poly = bays["A00"]
    cx = sum(p[0] for p in poly) / 4
    cy = sum(p[1] for p in poly) / 4
    pts = np.array([[cx, cy, 1.0]], dtype=np.float32)
    assigned = assign_points_to_bays(pts, bays)
    assert len(assigned["A00"]) == 1
    # should not appear in adjacent bay
    assert len(assigned["A01"]) == 0


# --- integration tests ---

def test_detector_on_clear_frame(cfg, detector):
    sim = LotSimulator(cfg, seed=10)
    frame = sim.generate_frame(dust_level=0.0, occupancy_prob=0.8)
    obs = detector.process(frame.points, timestamp=0.0)
    assert len(obs) == 52
    assert all(o.bay_id in cfg.all_bay_polygons() for o in obs)
    assert all(isinstance(o.state, OccupancyState) for o in obs)


def test_empty_lot_mostly_free(cfg):
    det = GeometricDetector(cfg)
    sim = LotSimulator(cfg, seed=20)
    frame = sim.generate_frame(dust_level=0.0, occupancy_prob=0.0)
    obs = det.process(frame.points)
    free_count = sum(1 for o in obs if o.state == OccupancyState.FREE)
    assert free_count >= 45, f"Expected mostly free, got {free_count}/52 free"


def test_full_lot_mostly_occupied(cfg):
    det = GeometricDetector(cfg)
    sim = LotSimulator(cfg, seed=30)
    # Run enough frames to warm up the temporal smoother
    for i in range(5):
        frame = sim.generate_frame(dust_level=0.0, occupancy_prob=1.0, timestamp=float(i))
        obs = det.process(frame.points, timestamp=float(i))
    occ_count = sum(1 for o in obs if o.state == OccupancyState.OCCUPIED)
    assert occ_count >= 40, f"Expected mostly occupied, got {occ_count}/52"


def test_temporal_smoothing_no_flicker(cfg):
    """Verify the smoother prevents single-frame state flips."""
    det = GeometricDetector(cfg)
    sim = LotSimulator(cfg, seed=40)
    # First establish occupied state
    for _ in range(4):
        frame = sim.generate_frame(dust_level=0.0, occupancy_prob=1.0)
        obs = det.process(frame.points)
    prev_states = {o.bay_id: o.state for o in obs}

    # One frame with empty lot — smoother should buffer
    frame = sim.generate_frame(dust_level=0.0, occupancy_prob=0.0)
    obs = det.process(frame.points)
    new_states = {o.bay_id: o.state for o in obs}

    flipped = sum(
        1 for bay in prev_states
        if prev_states[bay] != new_states[bay]
    )
    # With n_frames=3, at most the bays that were borderline should flip
    assert flipped <= 26, f"Too many bays flipped in one frame: {flipped}"
