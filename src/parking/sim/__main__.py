"""CLI: python -m parking.sim --frames 500 --dust 0.3 --out data/"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from parking.config import load_config
from parking.sim.simulator import LotSimulator


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic LiDAR parking frames")
    parser.add_argument("--frames", type=int, default=100, help="Number of frames to generate")
    parser.add_argument("--dust", type=float, default=0.0, help="Dust level 0-1")
    parser.add_argument("--out", type=Path, default=Path("data"), help="Output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--occupancy", type=float, default=0.6, help="Prior occupancy prob")
    parser.add_argument(
        "--format",
        choices=["npz", "pkl"],
        default="npz",
        help="Output format per frame",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    sim = LotSimulator(cfg, seed=args.seed)

    t0 = time.time()
    for i in tqdm(range(args.frames), desc="Generating frames"):
        frame = sim.generate_frame(
            dust_level=args.dust,
            timestamp=float(i) / 20.0,  # simulate 20 Hz
            occupancy_prob=args.occupancy,
        )
        stem = args.out / f"frame_{i:05d}"
        if args.format == "npz":
            label_arr = np.array(
                [[k, int(v)] for k, v in frame.labels.items()], dtype=object
            )
            np.savez_compressed(
                str(stem) + ".npz",
                points=frame.points,
                labels=label_arr,
                timestamp=np.float64(frame.timestamp),
                dust_level=np.float64(frame.dust_level),
            )
        else:
            with open(str(stem) + ".pkl", "wb") as f:
                pickle.dump(frame, f)

    elapsed = time.time() - t0
    print(f"\nSaved {args.frames} frames to {args.out}/ in {elapsed:.1f}s")
    print(f"Average {elapsed / args.frames * 1000:.1f} ms/frame")


if __name__ == "__main__":
    main()
