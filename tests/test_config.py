"""Tests for config loading and bay polygon generation."""

import pytest
from parking.config import load_config


def test_load_config():
    cfg = load_config()
    assert cfg.n_bays_per_row == 26
    assert len(cfg.sensors) == 4


def test_all_bay_polygons():
    cfg = load_config()
    bays = cfg.all_bay_polygons()
    assert len(bays) == 52
    assert "A00" in bays
    assert "B25" in bays


def test_bay_polygon_geometry():
    cfg = load_config()
    bays = cfg.all_bay_polygons()

    # Row A bays should be in positive Y
    for poly in [bays[f"A{i:02d}"] for i in range(26)]:
        ys = [p[1] for p in poly]
        assert all(y >= 0 for y in ys), "Row A bays must be at y >= 0"

    # Row B bays should be in negative Y
    for poly in [bays[f"B{i:02d}"] for i in range(26)]:
        ys = [p[1] for p in poly]
        assert all(y <= 0 for y in ys), "Row B bays must be at y <= 0"


def test_bay_polygon_dimensions():
    cfg = load_config()
    bays = cfg.all_bay_polygons()
    poly = bays["A00"]
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    assert abs(max(xs) - min(xs) - cfg.bay_width) < 1e-4
    assert abs(max(ys) - min(ys) - cfg.bay_depth) < 1e-4
