"""Tests for the pillar model (Phase 3)."""

import numpy as np
import pytest
import torch

from parking.detect.pillars import (
    GRID_H, GRID_W, N_CHANNELS,
    PillarOccupancyNet,
    points_to_bev,
)


def test_model_output_shape():
    model = PillarOccupancyNet()
    x = torch.zeros(4, N_CHANNELS, GRID_H, GRID_W)
    out = model(x)
    assert out.shape == (4,)


def test_model_param_count():
    model = PillarOccupancyNet()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 1_000_000, f"Model too large: {n_params:,} params"


def test_points_to_bev_empty():
    bev = points_to_bev(np.zeros((0, 3), dtype=np.float32), 0, 2.6, 3, 8)
    assert bev.shape == (N_CHANNELS, GRID_H, GRID_W)
    assert bev.sum() == 0.0


def test_points_to_bev_with_points():
    rng = np.random.default_rng(0)
    pts = np.stack([
        rng.uniform(0, 2.6, 50),
        rng.uniform(3, 8, 50),
        rng.uniform(0.2, 1.8, 50),
    ], axis=1).astype(np.float32)
    bev = points_to_bev(pts, 0.0, 2.6, 3.0, 8.0)
    assert bev.shape == (N_CHANNELS, GRID_H, GRID_W)
    assert bev.sum() > 0.0


def test_model_predict_proba_range():
    model = PillarOccupancyNet()
    x = torch.randn(8, N_CHANNELS, GRID_H, GRID_W)
    probs = model.predict_proba(x)
    assert probs.shape == (8,)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_onnx_export(tmp_path):
    """ONNX export + verify round-trip."""
    from parking.detect.train import export_onnx, verify_onnx
    import torch

    model = PillarOccupancyNet()
    pt_path = tmp_path / "test_model.pt"
    torch.save(model.state_dict(), pt_path)
    onnx_path = tmp_path / "test_model.onnx"
    export_onnx(pt_path, onnx_path)
    assert onnx_path.exists()
    verify_onnx(pt_path, onnx_path)
