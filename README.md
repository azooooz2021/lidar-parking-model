# LiDAR Smart Parking — Occupancy Detection Model

End-to-end pipeline for detecting parking bay occupancy from synthetic LiDAR
point clouds. Designed for a 52-bay outdoor lot with 4 solid-state sensors,
targeting deployment on an NVIDIA Jetson edge device.

## Architecture

```mermaid
flowchart TD
    A[configs/lot.yaml\nsingle source of truth] --> B[sim/\nSynthetic Simulator]
    B -->|LotFrame\npoints + GT labels| C[detect/geometric.py\nRANSAC · PiP · DBSCAN\nTemporal smoother]
    B -->|LotFrame| D[detect/pillars.py\nPillar encoder · BEV CNN]
    C --> E[eval/\nAccuracy · P/R · F1\nper dust level]
    D --> E
    C --> F[api/app.py\nFastAPI service]
    D --> F
    F -->|GET /bays| G[REST client]
    F -->|WS /stream| H[WebSocket client]
    F -->|GET /health| I[Ops dashboard]
```

## Project Layout

```
lidar-parking-model/
├── configs/lot.yaml          # Bay geometry, sensor poses, noise params
├── src/parking/
│   ├── config.py             # Config loader + LotConfig dataclass
│   ├── sim/                  # Phase 1: synthetic lot simulator
│   │   ├── geometry.py       # Box/cylinder/ground mesh samplers
│   │   ├── sensor.py         # FOV filter + dust degradation
│   │   ├── simulator.py      # LotSimulator — generates LotFrames
│   │   └── __main__.py       # CLI: python -m parking.sim
│   ├── detect/
│   │   ├── geometric.py      # Phase 2: RANSAC → PiP → DBSCAN → smoother
│   │   ├── pillars.py        # Phase 3: pillar encoder + BEV CNN
│   │   └── train.py          # Training script + ONNX export
│   ├── eval/
│   │   ├── harness.py        # Phase 4: evaluation loop + Markdown table
│   │   └── __main__.py       # CLI: python -m parking.eval
│   └── api/
│       └── app.py            # FastAPI: /bays  /stream  /health
├── tests/                    # pytest suite (one file per phase)
├── demo.py                   # Live terminal demo (Rich UI)
├── pyproject.toml
└── requirements.txt
```

## Quickstart

```bash
# Install
pip install -e ".[dev]"

# Phase 1 — generate 200 frames at dust level 0.3
python -m parking.sim --frames 200 --dust 0.3 --out data/

# Phase 2 — smoke test the geometric detector (runs with demo.py)
python demo.py --dust 0.0 --fps 5 --duration 10

# Phase 3 — train the pillar model and export to ONNX
python -m parking.detect.train --epochs 20 --export-onnx --out models/

# Phase 4 — evaluate both detectors across dust levels
python -m parking.eval --dust-levels 0.0 0.1 0.3 0.5 0.8

# Phase 4 — start the FastAPI service + web dashboard
uvicorn parking.api.app:app --reload
# then open http://localhost:8000 in a browser

# Run all tests
pytest -v
```

## Lot Geometry

| Parameter | Value |
|-----------|-------|
| Bays | 52 (2 rows × 26) |
| Bay size | 2.6 m × 5.0 m |
| Row length | 67.6 m |
| Aisle width | 6.0 m |
| Sensors | 4 × solid-state LiDAR, 5 m poles |
| Sensor positions | 14%, 38%, 62%, 86% of row length |
| LiDAR range | 80 m (20 Hz) |

```
Y
│   ┌──┬──┬─ … ──┬──┐  Row A (A00–A25)
│   │  │  │      │  │
3 m ├──┴──┴─ … ──┴──┤
│   S0      S1  S2  S3   ← sensors in aisle (y=0)
3 m ├──┬──┬─ … ──┬──┤
│   │  │  │      │  │
│   └──┴──┴─ … ──┴──┘  Row B (B00–B25)
└──────────────────────── X
    0                 67.6 m
```

## Web Dashboard

`uvicorn parking.api.app:app` serves a live dashboard at `http://localhost:8000`:

- **Live lot map** — all 52 bays rendered to scale over WebSocket at 20 Hz,
  coloured by detected state (free / occupied / uncertain), with sensor positions.
- **Ground-truth validation** — a white dot marks bays where a car is actually
  present; a dashed orange outline flags bays where the prediction disagrees
  with ground truth. A rolling live-accuracy figure is shown in the stats bar.
- **Runtime controls** — a dust slider (0 → 1) injects sandstorm degradation on
  the fly, and a detector selector hot-swaps between the geometric baseline and
  the learned pillar model (`models/pillar_best.pt`).
- **Sensor health** — per-sensor point-density status, polled every 2 s.
- **Offline evaluation table** — renders `data/eval_results.json` produced by
  `python -m parking.eval --out data/eval_results.md` (writes both `.md` and `.json`).

API endpoints: `GET /bays`, `GET /layout`, `GET /health`, `GET /eval`,
`POST /control {dust_level, detector}`, `WS /stream`.

## Evaluation Results

25 scenarios × 52 bays per dust level, temporal smoother warmed up per scenario
(`python -m parking.eval --dust-levels 0.0 0.1 0.3 0.5 0.8 --frames 25 --pillar-model models/pillar_best.pt`):

| Dust | Geo Acc | Geo P | Geo R | Geo F1 | Pillar Acc | Pillar P | Pillar R | Pillar F1 |
|------|---------|-------|-------|--------|------------|----------|----------|-----------|
| 0.00 | 0.998 | 0.997 | 1.000 | 0.999 | 0.992 | 0.994 | 0.992 | 0.993 |
| 0.10 | 0.999 | 0.999 | 1.000 | 0.999 | 0.996 | 0.997 | 0.996 | 0.997 |
| 0.30 | 0.996 | 0.994 | 1.000 | 0.997 | 0.996 | 0.996 | 0.997 | 0.997 |
| 0.50 | 0.994 | 0.990 | 1.000 | 0.995 | 0.992 | 0.992 | 0.995 | 0.994 |
| 0.80 | 0.994 | 0.990 | 1.000 | 0.995 | 0.992 | 0.995 | 0.992 | 0.994 |

Both detectors stay above 99 % accuracy even at dust level 0.8 (severe sandstorm).

## Dust / Saudi Climate Model

| Parameter | Clear (0) | Sandstorm (1) |
|-----------|-----------|---------------|
| Range noise (σ) | 2 cm | 15 cm |
| Point dropout | 1 % | 70 % |
| Max range | 80 m | 20 m |

## ONNX Export

The pillar model is exported with a fixed `(B, 32, 16, 8)` BEV input tensor,
compatible with TensorRT on the Jetson:

```bash
python -m parking.detect.train --epochs 1 --export-onnx --out models/
# Produces: models/pillar_best.onnx
# Verified with onnxruntime; max logit diff < 1e-4
```
