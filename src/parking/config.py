"""Load and expose the lot configuration from configs/lot.yaml."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_DEFAULT_CONFIG = Path(__file__).parents[2] / "configs" / "lot.yaml"


@dataclass
class SensorConfig:
    id: str
    x: float
    y: float
    z: float
    range_m: float
    hz: int
    fov_h_deg: float
    fov_v_deg: float
    points_per_scan: int


@dataclass
class LotConfig:
    n_rows: int
    n_bays_per_row: int
    bay_width: float
    bay_depth: float
    row_length: float
    aisle_width: float
    sensors: list[SensorConfig]
    cars: dict[str, Any]
    pedestrians: dict[str, Any]
    noise: dict[str, Any]
    detector: dict[str, Any]

    def bay_polygon(self, row: str, idx: int) -> list[tuple[float, float]]:
        """Return the 4 corner (x, y) coordinates of a bay polygon."""
        x0 = idx * self.bay_width
        x1 = x0 + self.bay_width
        half_aisle = self.aisle_width / 2
        if row.upper() == "A":
            y0 = half_aisle
            y1 = half_aisle + self.bay_depth
        else:
            y0 = -(half_aisle + self.bay_depth)
            y1 = -half_aisle
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    def all_bay_polygons(self) -> dict[str, list[tuple[float, float]]]:
        bays: dict[str, list[tuple[float, float]]] = {}
        for row in ("A", "B"):
            for i in range(self.n_bays_per_row):
                bay_id = f"{row}{i:02d}"
                bays[bay_id] = self.bay_polygon(row, i)
        return bays


def load_config(path: Path | str = _DEFAULT_CONFIG) -> LotConfig:
    with open(path) as f:
        raw = yaml.safe_load(f)

    sensors = [SensorConfig(**s) for s in raw["sensors"]]
    lot = raw["lot"]
    return LotConfig(
        n_rows=lot["n_rows"],
        n_bays_per_row=lot["n_bays_per_row"],
        bay_width=lot["bay_width"],
        bay_depth=lot["bay_depth"],
        row_length=lot["row_length"],
        aisle_width=lot["aisle_width"],
        sensors=sensors,
        cars=raw["cars"],
        pedestrians=raw["pedestrians"],
        noise=raw["noise"],
        detector=raw["detector"],
    )
