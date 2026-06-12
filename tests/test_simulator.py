"""Tests for the synthetic lot simulator (Phase 1)."""

import numpy as np
import pytest

from parking.config import load_config
from parking.sim.simulator import LotSimulator


@pytest.fixture(scope="module")
def sim():
    cfg = load_config()
    return LotSimulator(cfg, seed=0)


def test_frame_has_points(sim):
    frame = sim.generate_frame(dust_level=0.0, timestamp=0.0)
    assert frame.points.shape[1] == 3
    assert len(frame.points) > 100


def test_frame_labels_complete(sim):
    frame = sim.generate_frame(dust_level=0.0, timestamp=0.0)
    assert len(frame.labels) == 52
    assert all(isinstance(v, bool) for v in frame.labels.values())


def test_dust_reduces_points(sim):
    frame_clear = sim.generate_frame(dust_level=0.0, timestamp=0.0)
    frame_storm = sim.generate_frame(dust_level=1.0, timestamp=0.0)
    # severe storm should have significantly fewer points
    assert len(frame_storm.points) < len(frame_clear.points) * 0.7


def test_dust_level_stored(sim):
    frame = sim.generate_frame(dust_level=0.3, timestamp=5.0)
    assert frame.dust_level == pytest.approx(0.3)
    assert frame.timestamp == pytest.approx(5.0)


def test_points_dtype(sim):
    frame = sim.generate_frame()
    assert frame.points.dtype == np.float32


def test_reproducibility():
    cfg = load_config()
    s1 = LotSimulator(cfg, seed=42)
    s2 = LotSimulator(cfg, seed=42)
    f1 = s1.generate_frame(dust_level=0.2, timestamp=0.0)
    f2 = s2.generate_frame(dust_level=0.2, timestamp=0.0)
    np.testing.assert_array_equal(f1.points, f2.points)


def test_high_occupancy_more_points(sim):
    cfg = load_config()
    s = LotSimulator(cfg, seed=1)
    f_empty = s.generate_frame(dust_level=0.0, occupancy_prob=0.0)
    s2 = LotSimulator(cfg, seed=1)
    f_full = s2.generate_frame(dust_level=0.0, occupancy_prob=1.0)
    assert len(f_full.points) > len(f_empty.points)
