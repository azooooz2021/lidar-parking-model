"""demo.py — simulate 2 minutes of lot activity and print live bay states.

Usage:
    python demo.py
    python demo.py --dust 0.3 --fps 5
"""

from __future__ import annotations

import argparse
import sys
import time

from rich.console import Console
from rich.live import Live
from rich.table import Table

from parking.config import load_config
from parking.detect.geometric import GeometricDetector, OccupancyState
from parking.sim.simulator import LotSimulator


def make_table(observations: list, frame: int, dust: float, elapsed: float) -> Table:
    table = Table(
        title=f"LiDAR Parking — Frame {frame}  |  Dust {dust:.2f}  |  {elapsed:.1f}s elapsed",
        show_header=True,
    )
    table.add_column("Bay", style="bold")
    table.add_column("State", justify="center")
    table.add_column("Conf", justify="right")
    table.add_column("Pts", justify="right")

    state_style = {
        OccupancyState.OCCUPIED: "[red]OCCUPIED[/red]",
        OccupancyState.FREE: "[green]free[/green]",
        OccupancyState.UNCERTAIN: "[yellow]uncertain[/yellow]",
    }
    # split into two columns: row A then row B
    row_a = [o for o in observations if o.bay_id.startswith("A")]
    row_b = [o for o in observations if o.bay_id.startswith("B")]
    for a, b in zip(row_a, row_b):
        table.add_row(
            a.bay_id,
            state_style[a.state],
            f"{a.confidence:.2f}",
            str(a.point_count),
        )
        table.add_row(
            b.bay_id,
            state_style[b.state],
            f"{b.confidence:.2f}",
            str(b.point_count),
        )

    occ_count = sum(1 for o in observations if o.state == OccupancyState.OCCUPIED)
    table.caption = f"Occupied: {occ_count} / {len(observations)}"
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Live parking lot demo")
    parser.add_argument("--dust", type=float, default=0.0)
    parser.add_argument("--fps", type=int, default=10, help="Simulation FPS (up to 20)")
    parser.add_argument("--duration", type=float, default=120.0, help="Seconds to simulate")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    cfg = load_config()
    sim = LotSimulator(cfg, seed=args.seed)
    det = GeometricDetector(cfg)
    console = Console()

    interval = 1.0 / args.fps
    total_frames = int(args.duration * args.fps)
    t_start = time.time()

    with Live(console=console, refresh_per_second=args.fps) as live:
        for frame_idx in range(total_frames):
            sim_time = frame_idx / 20.0
            frame = sim.generate_frame(
                dust_level=args.dust,
                timestamp=sim_time,
                occupancy_prob=0.6,
            )
            obs = det.process(frame.points, timestamp=sim_time)
            elapsed = time.time() - t_start
            table = make_table(obs, frame_idx, args.dust, elapsed)
            live.update(table)
            time.sleep(interval)

    console.print("[bold green]Demo complete.[/bold green]")


if __name__ == "__main__":
    main()
