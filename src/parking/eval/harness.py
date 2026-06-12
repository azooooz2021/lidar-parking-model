"""Evaluation harness: compare detectors across dust levels."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from parking.config import LotConfig, load_config


@dataclass
class DustLevelResult:
    dust_level: float
    n_frames: int
    n_bays: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    tn: int
    fn: int


def evaluate_detector(
    detector_factory: Callable[[], Callable[[np.ndarray], dict[str, bool]]],
    cfg: LotConfig,
    dust_levels: list[float],
    frames_per_level: int = 50,
    seed: int = 99,
    warmup_frames: int = 5,
) -> list[DustLevelResult]:
    """Run a detector across multiple dust levels and collect metrics.

    For each evaluation scenario, the bay occupancy pattern is fixed for
    (warmup_frames + 1) frames so the temporal smoother can converge, then
    the final frame's prediction is compared against ground truth.  This
    avoids penalising the smoother for random per-frame occupancy changes.

    detector_factory: callable that returns a fresh detector function (so
    temporal smoother state never bleeds across scenarios / dust levels).
    """
    results = []
    rng = np.random.default_rng(seed)
    bay_ids = list(cfg.all_bay_polygons().keys())
    n_bays = len(bay_ids)

    for dust in dust_levels:
        tp = fp = tn = fn = 0

        for _ in range(frames_per_level):
            # Fix occupancy pattern for this scenario
            occupied_mask = rng.random(n_bays) < 0.6
            gt_labels = dict(zip(bay_ids, occupied_mask.tolist()))

            detector_fn = detector_factory()

            # Warm up smoother: run warmup_frames with stable occupancy
            for _ in range(warmup_frames + 1):
                frame = _generate_fixed_frame(cfg, dust, gt_labels, rng)
                predictions = detector_fn(frame.points)

            for bay_id, gt_occ in gt_labels.items():
                pred_occ = predictions.get(bay_id, False)
                if gt_occ and pred_occ:
                    tp += 1
                elif gt_occ and not pred_occ:
                    fn += 1
                elif not gt_occ and pred_occ:
                    fp += 1
                else:
                    tn += 1

        total = tp + fp + tn + fn
        accuracy = (tp + tn) / total if total else 0
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) else 0
        )

        results.append(DustLevelResult(
            dust_level=dust,
            n_frames=frames_per_level,
            n_bays=n_bays,
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1=f1,
            tp=tp, fp=fp, tn=tn, fn=fn,
        ))

    return results


def _generate_fixed_frame(
    cfg: LotConfig,
    dust_level: float,
    gt_labels: dict[str, bool],
    rng: np.random.Generator,
):
    """Generate a point cloud whose bay occupancy matches gt_labels exactly."""
    from parking.sim.simulator import LotFrame, _sample_car
    from parking.sim.geometry import ground_plane_points, cylinder_surface_points
    from parking.sim.sensor import sensor_visibility_filter, apply_dust_degradation

    bays = cfg.all_bay_polygons()
    car_cfg = cfg.cars
    noise_cfg = cfg.noise

    all_pts = []

    # ground
    x_min, x_max = 0.0, cfg.row_length
    y_min = -(cfg.aisle_width / 2 + cfg.bay_depth + 2)
    y_max = cfg.aisle_width / 2 + cfg.bay_depth + 2
    all_pts.append(ground_plane_points(x_min, x_max, y_min, y_max, 2000, rng))

    # cars in occupied bays
    for bay_id, occ in gt_labels.items():
        if not occ:
            continue
        bad = bool(rng.random() < car_cfg["bad_parking_prob"])
        pts, *_ = _sample_car(bays[bay_id], car_cfg, rng, bad_parking=bad)
        all_pts.append(pts)

    # pedestrians
    n_peds = int(rng.integers(0, cfg.pedestrians["max_per_frame"] + 1))
    for _ in range(n_peds):
        px = float(rng.uniform(0, cfg.row_length))
        py = float(rng.uniform(-cfg.aisle_width / 2, cfg.aisle_width / 2))
        ph = float(rng.normal(cfg.pedestrians["height_mean"], cfg.pedestrians["height_std"]))
        all_pts.append(cylinder_surface_points(px, py, ph, cfg.pedestrians["radius"], 80, rng))

    world_pts = np.concatenate(all_pts, axis=0)

    sensor_clouds = []
    for sensor in cfg.sensors:
        visible = sensor_visibility_filter(world_pts, sensor)
        degraded = apply_dust_degradation(visible, sensor, dust_level, rng, noise_cfg)
        sensor_clouds.append(degraded)

    merged = np.concatenate(sensor_clouds) if sensor_clouds else np.zeros((0, 3), np.float32)
    return LotFrame(merged, gt_labels, 0.0, dust_level)


def format_results_table(
    geometric: list[DustLevelResult],
    pillar: list[DustLevelResult] | None = None,
) -> str:
    """Return a Markdown results table."""
    lines = []
    lines.append("## Evaluation Results\n")

    header = "| Dust | Geo Acc | Geo P | Geo R | Geo F1 |"
    sep = "|------|---------|-------|-------|--------|"
    if pillar:
        header += " Pil Acc | Pil P | Pil R | Pil F1 |"
        sep += "---------|-------|-------|--------|"
    lines.append(header)
    lines.append(sep)

    for i, g in enumerate(geometric):
        row = (
            f"| {g.dust_level:.2f} "
            f"| {g.accuracy:.3f}   "
            f"| {g.precision:.3f} "
            f"| {g.recall:.3f} "
            f"| {g.f1:.3f}  |"
        )
        if pillar:
            p = pillar[i]
            row += (
                f" {p.accuracy:.3f}   "
                f"| {p.precision:.3f} "
                f"| {p.recall:.3f} "
                f"| {p.f1:.3f}  |"
            )
        lines.append(row)

    return "\n".join(lines)
