"""Training script for the pillar occupancy model.

Usage:
    python -m parking.detect.train --epochs 20 --dust-max 0.8 --out models/
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from parking.config import load_config
from parking.detect.pillars import (
    GRID_H, GRID_W, N_CHANNELS,
    PillarOccupancyNet,
    points_to_bev,
)
from parking.sim.simulator import LotSimulator


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class BayDataset(Dataset):
    """Each sample = one bay crop from one synthetic frame."""

    def __init__(
        self,
        n_frames: int,
        dust_max: float,
        seed: int,
        occupancy_prob: float = 0.6,
    ) -> None:
        cfg = load_config()
        sim = LotSimulator(cfg, seed=seed)
        bay_polygons = cfg.all_bay_polygons()

        self._samples: list[tuple[np.ndarray, float]] = []

        rng = np.random.default_rng(seed)
        dust_levels = rng.uniform(0.0, dust_max, n_frames)

        for i in range(n_frames):
            frame = sim.generate_frame(
                dust_level=float(dust_levels[i]),
                timestamp=float(i),
                occupancy_prob=occupancy_prob,
            )
            pts = frame.points
            for bay_id, poly in bay_polygons.items():
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                bev = points_to_bev(pts, min(xs), max(xs), min(ys), max(ys))
                label = float(frame.labels[bay_id])
                self._samples.append((bev, label))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        bev, label = self._samples[idx]
        return torch.from_numpy(bev), torch.tensor(label, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    out_dir: Path,
    n_frames_train: int = 200,
    n_frames_val: int = 50,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    dust_max: float = 0.8,
    seed: int = 42,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building train dataset ({n_frames_train} frames) ...")
    train_ds = BayDataset(n_frames_train, dust_max, seed=seed)
    print(f"Building val dataset ({n_frames_val} frames) ...")
    val_ds = BayDataset(n_frames_val, dust_max, seed=seed + 1000)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = PillarOccupancyNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    best_val_acc = 0.0
    best_path = out_dir / "pillar_best.pt"

    for epoch in range(1, epochs + 1):
        # --- train ---
        model.train()
        train_loss = 0.0
        for bev, labels in train_loader:
            optimizer.zero_grad()
            logits = model(bev)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(bev)
        train_loss /= len(train_ds)

        # --- val ---
        model.eval()
        correct = 0
        with torch.no_grad():
            for bev, labels in val_loader:
                preds = (torch.sigmoid(model(bev)) > 0.5).float()
                correct += (preds == labels).sum().item()
        val_acc = correct / len(val_ds)

        print(f"Epoch {epoch:3d}/{epochs}  loss={train_loss:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_path)

    print(f"\nBest val accuracy: {best_val_acc:.4f}")
    print(f"Model saved to {best_path}")
    return best_path


# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------

def export_onnx(model_path: Path, out_path: Path) -> None:
    model = PillarOccupancyNet()
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    dummy = torch.zeros(1, N_CHANNELS, GRID_H, GRID_W)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["bev"],
        output_names=["logit"],
        dynamic_axes={"bev": {0: "batch_size"}, "logit": {0: "batch_size"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"ONNX model exported to {out_path}")


def verify_onnx(pt_path: Path, onnx_path: Path, n_samples: int = 20) -> None:
    """Check that ONNX outputs match PyTorch outputs within tolerance."""
    import onnxruntime as ort

    model = PillarOccupancyNet()
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    model.eval()

    session = ort.InferenceSession(str(onnx_path))
    rng = np.random.default_rng(99)

    max_diff = 0.0
    for _ in range(n_samples):
        bev = rng.standard_normal((1, N_CHANNELS, GRID_H, GRID_W)).astype(np.float32)
        with torch.no_grad():
            pt_logit = float(model(torch.from_numpy(bev))[0])
        onnx_logit = float(session.run(None, {"bev": bev})[0][0])
        diff = abs(pt_logit - onnx_logit)
        max_diff = max(max_diff, diff)

    print(f"ONNX verification: max abs logit diff over {n_samples} samples = {max_diff:.6f}")
    if max_diff < 1e-4:
        print("PASSED")
    else:
        raise RuntimeError(f"ONNX mismatch too large: {max_diff}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train pillar occupancy model")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--frames-train", type=int, default=200)
    parser.add_argument("--frames-val", type=int, default=50)
    parser.add_argument("--dust-max", type=float, default=0.8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()

    pt_path = train(
        out_dir=args.out,
        n_frames_train=args.frames_train,
        n_frames_val=args.frames_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dust_max=args.dust_max,
        seed=args.seed,
    )

    if args.export_onnx:
        onnx_path = args.out / "pillar_best.onnx"
        export_onnx(pt_path, onnx_path)
        verify_onnx(pt_path, onnx_path)


if __name__ == "__main__":
    main()
