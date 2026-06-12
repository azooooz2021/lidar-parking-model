"""CLI: python -m parking.eval --dust-levels 0.0 0.1 0.3 0.5 0.8"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from parking.config import load_config
from parking.detect.geometric import GeometricDetector, OccupancyState
from parking.eval.harness import evaluate_detector, format_results_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate detectors across dust levels")
    parser.add_argument(
        "--dust-levels", nargs="+", type=float,
        default=[0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8],
    )
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--pillar-model", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config()

    def make_geo_fn():
        det = GeometricDetector(cfg)
        def fn(pts):
            obs = det.process(pts, timestamp=0.0)
            return {o.bay_id: o.state == OccupancyState.OCCUPIED for o in obs}
        return fn

    print(f"Evaluating geometric detector over {len(args.dust_levels)} dust levels …")
    geo_results = evaluate_detector(make_geo_fn, cfg, args.dust_levels, args.frames, args.seed)

    pillar_results = None
    if args.pillar_model and args.pillar_model.exists():
        from parking.detect.pillars import PillarDetector

        def make_pil_fn():
            pil = PillarDetector(args.pillar_model, cfg.all_bay_polygons())
            def fn(pts):
                probs = pil.predict(pts)
                return {bay_id: p > 0.5 for bay_id, p in probs.items()}
            return fn

        print("Evaluating pillar model …")
        pillar_results = evaluate_detector(make_pil_fn, cfg, args.dust_levels, args.frames, args.seed)

    table = format_results_table(geo_results, pillar_results)
    print("\n" + table)

    if args.out:
        args.out.write_text(table)
        json_path = args.out.with_suffix(".json")
        json_path.write_text(json.dumps({
            "frames_per_level": args.frames,
            "geometric": [asdict(r) for r in geo_results],
            "pillar": [asdict(r) for r in pillar_results] if pillar_results else None,
        }, indent=2))
        print(f"\nResults saved to {args.out} and {json_path}")


if __name__ == "__main__":
    main()
