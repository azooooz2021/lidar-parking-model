"""FastAPI service.

Endpoints:
  GET  /            — web dashboard (live lot map + validation panel)
  GET  /bays        — current bay states (latest processed frame)
  GET  /layout      — lot geometry (bay polygons, sensors) for the dashboard
  GET  /health      — per-sensor point-density metrics
  GET  /eval        — saved evaluation results (run `python -m parking.eval`)
  POST /control     — set dust level / active detector at runtime
  WS   /stream      — live bay-state updates (one JSON message per frame)

Run:
    uvicorn parking.api.app:app --reload
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from parking.config import load_config
from parking.detect.geometric import GeometricDetector, OccupancyState
from parking.sim.simulator import LotSimulator

_STATIC_DIR = Path(__file__).parent / "static"
_EVAL_RESULTS = Path(__file__).parents[3] / "data" / "eval_results.json"
_MODELS_DIR = Path(__file__).parents[3] / "models"


def _find_pillar_model() -> Path | None:
    """Prefer the ONNX export (runs without torch); fall back to the .pt."""
    for name in ("pillar_best.onnx", "pillar_best.pt"):
        path = _MODELS_DIR / name
        if path.exists():
            return path
    return None

# ---------------------------------------------------------------------------
# App-level shared state
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(application: FastAPI):
    global _bg_task
    _bg_task = asyncio.create_task(_frame_loop())
    yield
    _bg_task.cancel()


app = FastAPI(title="LiDAR Parking", version="0.2.0", lifespan=lifespan)

_cfg = load_config()
_sim = LotSimulator(_cfg, seed=0)
_detector = GeometricDetector(_cfg)
_pillar_detector = None  # lazily loaded on first switch

_latest_frame_ts: float = 0.0
_latest_states: list[dict[str, Any]] = []
_sensor_densities: dict[str, float] = {s.id: 0.0 for s in _cfg.sensors}

# runtime controls (mutated via POST /control)
_dust_level: float = 0.0
_active_detector: str = "geometric"

# persistent ground-truth occupancy with slow churn (arrivals/departures)
_gt_rng = np.random.default_rng(123)
_bay_ids = list(_cfg.all_bay_polygons().keys())
_gt_labels: dict[str, bool] = {b: bool(_gt_rng.random() < 0.6) for b in _bay_ids}
_CHURN_PROB = 0.04  # per frame: ~1 arrival/departure every ~1.25 s at 20 Hz

# rolling per-frame accuracy (prediction vs ground truth)
_accuracy_window: deque[float] = deque(maxlen=200)

# background task handle
_bg_task: asyncio.Task | None = None
_subscribers: list[WebSocket] = []


def _get_pillar_detector():
    global _pillar_detector
    if _pillar_detector is None:
        from parking.detect.pillars import PillarDetector
        _pillar_detector = PillarDetector(_find_pillar_model(), _cfg.all_bay_polygons())
    return _pillar_detector


def _run_detector(points: np.ndarray, timestamp: float) -> list[dict[str, Any]]:
    """Run the active detector and return normalised per-bay state dicts."""
    if _active_detector == "pillar":
        probs = _get_pillar_detector().predict(points)
        return [
            {
                "bay_id": bay_id,
                "state": "occupied" if p > 0.5 else "free",
                "confidence": round(p if p > 0.5 else 1.0 - p, 3),
                "timestamp": round(timestamp, 3),
                "point_count": 0,
            }
            for bay_id, p in probs.items()
        ]
    observations = _detector.process(points, timestamp=timestamp)
    return [
        {
            "bay_id": o.bay_id,
            "state": o.state.value,
            "confidence": round(o.confidence, 3),
            "timestamp": round(o.timestamp, 3),
            "point_count": o.point_count,
        }
        for o in observations
    ]


# ---------------------------------------------------------------------------
# Background frame generator
# ---------------------------------------------------------------------------

async def _frame_loop(interval: float = 0.05) -> None:
    """Continuously generate frames and broadcast to WS subscribers."""
    global _latest_frame_ts, _latest_states, _sensor_densities
    t = 0.0
    while True:
        # slow occupancy churn: occasionally a car arrives or departs
        if _gt_rng.random() < _CHURN_PROB:
            bay = _bay_ids[int(_gt_rng.integers(len(_bay_ids)))]
            _gt_labels[bay] = not _gt_labels[bay]

        frame = _sim.generate_frame(
            dust_level=_dust_level, timestamp=t, labels=_gt_labels
        )
        states = _run_detector(frame.points, timestamp=t)

        correct = sum(
            1 for s in states
            if (s["state"] == "occupied") == frame.labels.get(s["bay_id"], False)
        )
        frame_acc = correct / len(states) if states else 0.0
        _accuracy_window.append(frame_acc)

        for s in states:
            s["gt"] = frame.labels.get(s["bay_id"], False)

        _latest_frame_ts = t
        _latest_states = states

        # compute per-sensor point density
        pts = frame.points
        for sensor in _cfg.sensors:
            if len(pts):
                dist = np.sqrt((pts[:, 0] - sensor.x) ** 2 + (pts[:, 1] - sensor.y) ** 2)
                nearby = int((dist < 20.0).sum())
            else:
                nearby = 0
            _sensor_densities[sensor.id] = float(nearby)

        msg = json.dumps({
            "frame": int(t * 20),
            "dust_level": _dust_level,
            "detector": _active_detector,
            "n_points": int(len(pts)),
            "accuracy": round(float(np.mean(_accuracy_window)), 4),
            "bays": _latest_states,
        })
        dead: list[WebSocket] = []
        for ws in _subscribers:
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            _subscribers.remove(ws)

        t += 1.0 / 20.0
        await asyncio.sleep(interval)


# ---------------------------------------------------------------------------
# REST endpoints
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def dashboard() -> FileResponse:
    return FileResponse(_STATIC_DIR / "index.html")


@app.get("/bays", summary="Current bay occupancy states")
async def get_bays() -> JSONResponse:
    return JSONResponse(
        content={
            "timestamp": round(_latest_frame_ts, 3),
            "bays": _latest_states,
        }
    )


@app.get("/layout", summary="Lot geometry for visualisation")
async def get_layout() -> JSONResponse:
    return JSONResponse(content={
        "lot": {
            "row_length": _cfg.row_length,
            "bay_width": _cfg.bay_width,
            "bay_depth": _cfg.bay_depth,
            "aisle_width": _cfg.aisle_width,
            "n_bays_per_row": _cfg.n_bays_per_row,
        },
        "bays": {bay_id: poly for bay_id, poly in _cfg.all_bay_polygons().items()},
        "sensors": [
            {"id": s.id, "x": s.x, "y": s.y, "z": s.z, "range_m": s.range_m}
            for s in _cfg.sensors
        ],
        "detectors": ["geometric"] + (["pillar"] if _find_pillar_model() else []),
    })


@app.get("/health", summary="Per-sensor point-density health metrics")
async def get_health() -> JSONResponse:
    sensors_info = []
    for sensor in _cfg.sensors:
        density = _sensor_densities.get(sensor.id, 0.0)
        status = "ok" if density > 10 else ("warn" if density > 2 else "low")
        sensors_info.append({
            "sensor_id": sensor.id,
            "nearby_point_count": int(density),
            "status": status,
        })
    return JSONResponse(content={"sensors": sensors_info})


@app.get("/eval", summary="Saved offline evaluation results")
async def get_eval() -> JSONResponse:
    if not _EVAL_RESULTS.exists():
        return JSONResponse(
            status_code=404,
            content={"detail": "No results yet — run: python -m parking.eval --out data/eval_results.md"},
        )
    return JSONResponse(content=json.loads(_EVAL_RESULTS.read_text()))


class ControlRequest(BaseModel):
    dust_level: float | None = Field(default=None, ge=0.0, le=1.0)
    detector: str | None = Field(default=None, pattern="^(geometric|pillar)$")


@app.post("/control", summary="Set dust level / active detector")
async def set_control(req: ControlRequest) -> JSONResponse:
    global _dust_level, _active_detector
    if req.dust_level is not None:
        _dust_level = req.dust_level
    if req.detector is not None:
        if req.detector == "pillar" and not _find_pillar_model():
            return JSONResponse(
                status_code=400,
                content={"detail": f"No pillar model found in {_MODELS_DIR}"},
            )
        _active_detector = req.detector
        _accuracy_window.clear()
    return JSONResponse(content={"dust_level": _dust_level, "detector": _active_detector})


# ---------------------------------------------------------------------------
# WebSocket endpoint
# ---------------------------------------------------------------------------

@app.websocket("/stream")
async def stream(ws: WebSocket) -> None:
    await ws.accept()
    _subscribers.append(ws)
    try:
        while True:
            await ws.receive_text()  # keep alive; client can send anything
    except WebSocketDisconnect:
        if ws in _subscribers:
            _subscribers.remove(ws)
