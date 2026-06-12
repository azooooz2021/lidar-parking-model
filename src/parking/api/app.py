"""FastAPI service.

Endpoints:
  GET  /bays        — current bay states (latest processed frame)
  GET  /health      — per-sensor point-density metrics
  WS   /stream      — live bay-state updates (one JSON message per frame)

Run:
    uvicorn parking.api.app:app --reload
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from parking.config import load_config
from parking.detect.geometric import GeometricDetector, OccupancyState
from parking.sim.simulator import LotSimulator

# ---------------------------------------------------------------------------
# App-level shared state
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(application: FastAPI):
    global _bg_task
    _bg_task = asyncio.create_task(_frame_loop())
    yield
    _bg_task.cancel()


app = FastAPI(title="LiDAR Parking", version="0.1.0", lifespan=lifespan)

_cfg = load_config()
_sim = LotSimulator(_cfg, seed=0)
_detector = GeometricDetector(_cfg)

_latest_frame_ts: float = 0.0
_latest_states: list[dict[str, Any]] = []
_sensor_densities: dict[str, float] = {s.id: 0.0 for s in _cfg.sensors}

# background task handle
_bg_task: asyncio.Task | None = None
_subscribers: list[WebSocket] = []


# ---------------------------------------------------------------------------
# Background frame generator
# ---------------------------------------------------------------------------

async def _frame_loop(dust_level: float = 0.0, interval: float = 0.05) -> None:
    """Continuously generate frames and broadcast to WS subscribers."""
    global _latest_frame_ts, _latest_states, _sensor_densities
    t = 0.0
    while True:
        frame = _sim.generate_frame(dust_level=dust_level, timestamp=t)
        observations = _detector.process(frame.points, timestamp=t)

        _latest_frame_ts = t
        _latest_states = [
            {
                "bay_id": o.bay_id,
                "state": o.state.value,
                "confidence": round(o.confidence, 3),
                "timestamp": round(o.timestamp, 3),
                "point_count": o.point_count,
            }
            for o in observations
        ]

        # compute per-sensor point density
        pts = frame.points
        for sensor in _cfg.sensors:
            dx = pts[:, 0] - sensor.x if len(pts) else np.array([])
            dy = pts[:, 1] - sensor.y if len(pts) else np.array([])
            dist = np.sqrt(dx**2 + dy**2) if len(pts) else np.array([])
            nearby = (dist < 20.0).sum() if len(pts) else 0
            _sensor_densities[sensor.id] = float(nearby)

        msg = json.dumps({"frame": int(t * 20), "bays": _latest_states})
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

@app.get("/bays", summary="Current bay occupancy states")
async def get_bays() -> JSONResponse:
    return JSONResponse(
        content={
            "timestamp": round(_latest_frame_ts, 3),
            "bays": _latest_states,
        }
    )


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
