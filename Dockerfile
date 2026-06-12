# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Stage 1 — trainer: trains the pillar model on synthetic data and exports
# it to ONNX. Uses the CPU-only torch wheel to keep the download small.
# This stage is discarded; only the .onnx artifact moves to the runtime image.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS trainer

WORKDIR /app

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY configs ./configs
COPY src ./src
RUN pip install --no-cache-dir -e ".[train]"

ARG TRAIN_EPOCHS=20
RUN python -m parking.detect.train --epochs ${TRAIN_EPOCHS} --export-onnx --out models/

# ---------------------------------------------------------------------------
# Stage 2 — runtime: no torch, no onnx exporter — just onnxruntime inference,
# the simulator, the geometric detector, and the FastAPI dashboard.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

WORKDIR /app

COPY pyproject.toml ./
COPY configs ./configs
COPY src ./src
RUN pip install --no-cache-dir -e .

COPY --from=trainer /app/models/pillar_best.onnx ./models/pillar_best.onnx

EXPOSE 8000
ENV PORT=8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health')" || exit 1

# shell form so cloud platforms (Cloud Run, Heroku, …) can inject $PORT
CMD uvicorn parking.api.app:app --host 0.0.0.0 --port ${PORT}
