# 🅿️ LiDAR Smart Parking

**Can you tell which parking bays are occupied using nothing but LiDAR point clouds — even in the middle of a Saudi sandstorm?**

This project answers that question with a complete, working pipeline: a physics-inspired simulator that generates realistic LiDAR scans of a 52-bay parking lot, two different detection approaches (one classic geometry, one deep learning), an evaluation harness that stress-tests both under increasing dust, and a live web dashboard where you can watch it all happen in real time.

Everything runs on a laptop. No real LiDAR hardware needed — the simulator *is* the lot.

## The Dashboard

Start the server, open your browser, and watch the lot live:

```bash
uvicorn parking.api.app:app
# → http://localhost:8000
```

![Live dashboard — lot map with real-time occupancy, ground-truth validation, dust slider and detector switching](docs/dashboard.png)

What you're looking at:

- 🟩🟥 **Live lot map** — all 52 bays, streamed over WebSocket at 20 Hz. Green is free, red is occupied, yellow is uncertain.
- ⚪ **Ground-truth dots** — a white dot means a car is *actually* parked there. If a bay's prediction disagrees with reality, it gets a dashed orange outline and counts toward "Mismatches".
- 🌪️ **Dust slider** — drag it and watch a sandstorm roll in: the point cloud thins out (31k → 18k points at dust 0.6) and the detectors have to work harder.
- 🔁 **Detector switch** — hot-swap between the geometric baseline and the trained neural network, live, and compare their rolling accuracy.
- 📡 **Sensor health** — per-sensor point density, so you'd notice a dead sensor immediately.
- 📊 **Evaluation table** — the offline benchmark results, rendered right in the page.

## How It Was Made

The project was built in five phases, each one a working, tested milestone:

**Phase 1 — Simulate the lot.** Instead of buying four LiDAR sensors and a parking lot, we built a synthetic one. The simulator samples point clouds from car-shaped boxes, pedestrian cylinders, and a ground plane, then runs them through each sensor's field-of-view and range limits. A "dust" parameter (0 = clear day, 1 = severe sandstorm) adds range noise, random point dropout, and shrinks the maximum range — modeled on what sand actually does to LiDAR returns.

**Phase 2 — The classic approach.** A geometric detector that needs zero training: RANSAC strips away the ground plane, point-in-polygon assigns the remaining points to bays, DBSCAN clusters them to reject stray noise, and a temporal smoother stops the answer flickering between frames. Old-school computer vision, and it works remarkably well.

**Phase 3 — The learned approach.** A small neural network (~200K parameters — tiny by deep learning standards) inspired by PointPillars: each bay's points are rasterized into a bird's-eye-view grid, and a compact 2D CNN decides "car or no car". It's trained entirely on simulator data and exports to ONNX so it could run on an NVIDIA Jetson at the edge.

**Phase 4 — Prove it works.** An evaluation harness that freezes a random occupancy pattern, lets the temporal smoother settle, then grades every bay against ground truth — repeated across hundreds of scenarios and five dust levels. Plus a FastAPI service exposing the whole thing as a REST + WebSocket API.

**Phase 5 — See it work.** The live dashboard above: a single self-contained HTML page (no build step, no framework) that draws the lot as SVG and validates predictions against ground truth in real time.

## The Results

Both detectors were benchmarked on 25 scenarios × 52 bays per dust level:

| Dust level | Geometric accuracy | Neural net accuracy |
|------------|-------------------|---------------------|
| 0.0 (clear day) | 99.8% | 99.2% |
| 0.1 | 99.9% | 99.6% |
| 0.3 | 99.6% | 99.6% |
| 0.5 | 99.4% | 99.2% |
| 0.8 (severe sandstorm) | **99.4%** | **99.2%** |

The headline: **both detectors stay above 99% accuracy even in a severe sandstorm.** Full precision/recall/F1 breakdown lives in `data/eval_results.md` after you run the eval.

## Technology Stack

| Layer | Tech | Why |
|-------|------|-----|
| Simulation | **NumPy** + **Shapely** | Fast vectorized point sampling; polygon math for bays |
| Geometric detector | **scikit-learn** (DBSCAN) + custom RANSAC | No training data needed, fully explainable |
| Learned detector | **PyTorch** → **ONNX** | ~200K-param pillar/BEV CNN, Jetson-deployable via ONNX Runtime |
| API | **FastAPI** + **WebSockets** | Async REST + 20 Hz live streaming from one process |
| Dashboard | **Vanilla JS + SVG** | Single HTML file, zero build step, served by the API itself |
| Testing | **pytest** (29 tests) | Every phase has its own test file |
| Deployment | **Docker** (multi-stage) | Build stage trains the model; runtime image is torch-free (ONNX only) |
| Config | **YAML** (`configs/lot.yaml`) | One source of truth for bay geometry, sensors, and noise |

## Quickstart

### Option A — Docker (recommended for deployment)

One command builds everything — it even trains the neural network inside the
build, so a fresh clone needs no setup at all:

```bash
docker compose up --build
# → open http://localhost:8000
```

The image is multi-stage: a throwaway build stage installs PyTorch (CPU),
trains the pillar model on synthetic data and exports it to ONNX; the final
runtime image ships **without PyTorch** — just onnxruntime — keeping it small
and cloud-friendly. It respects the `PORT` env var, so it deploys unchanged to
Cloud Run, App Runner, Azure Container Apps, etc.

```bash
# deploy to Google Cloud Run, for example:
gcloud run deploy lidar-parking --source . --allow-unauthenticated
```

### Option B — Local Python

```bash
# install (Python 3.11+) — [dev] includes torch for training + tests
pip install -e ".[dev]"

# run the tests
pytest -v

# generate synthetic frames
python -m parking.sim --frames 200 --dust 0.3 --out data/

# train the neural net + export ONNX
python -m parking.detect.train --epochs 20 --export-onnx --out models/

# benchmark both detectors across dust levels
python -m parking.eval --dust-levels 0.0 0.1 0.3 0.5 0.8 \
    --pillar-model models/pillar_best.pt --out data/eval_results.md

# launch the live dashboard
uvicorn parking.api.app:app
# → open http://localhost:8000
```

There's also a terminal-only demo if you don't want a browser: `python demo.py --dust 0.3`.

## The Simulated Lot

A 52-bay outdoor lot (2 rows × 26 bays, each 2.6 m × 5.0 m) watched by four solid-state LiDAR sensors on 5 m poles along the central aisle:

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

The dust model interpolates between a clear day and a full sandstorm:

| Parameter | Clear (0) | Sandstorm (1) |
|-----------|-----------|---------------|
| Range noise (σ) | 2 cm | 15 cm |
| Point dropout | 1% | 70% |
| Max sensing range | 80 m | 20 m |

## Project Layout

```
lidar-parking-model/
├── configs/lot.yaml          # bay geometry, sensor poses, noise params
├── src/parking/
│   ├── sim/                  # Phase 1 — synthetic LiDAR simulator
│   ├── detect/geometric.py   # Phase 2 — RANSAC + DBSCAN baseline
│   ├── detect/pillars.py     # Phase 3 — pillar/BEV neural net (+ train.py)
│   ├── eval/                 # Phase 4 — benchmark harness
│   └── api/                  # Phase 4/5 — FastAPI service + dashboard
├── tests/                    # pytest suite, one file per phase
├── docs/dashboard.png        # dashboard screenshot
├── Dockerfile                # multi-stage: train → slim ONNX runtime
├── docker-compose.yml
└── demo.py                   # terminal demo (Rich)
```

## API Reference

| Endpoint | What it does |
|----------|--------------|
| `GET /` | The dashboard |
| `GET /bays` | Current occupancy of all 52 bays |
| `GET /layout` | Lot geometry for rendering |
| `GET /health` | Per-sensor point-density health |
| `GET /eval` | Saved benchmark results |
| `POST /control` | Set `{"dust_level": 0-1, "detector": "geometric" or "pillar"}` |
| `WS /stream` | Live bay states + ground truth + rolling accuracy, 20 Hz |
