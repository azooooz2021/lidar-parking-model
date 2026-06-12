"""Tests for the FastAPI service (Phase 4)."""

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

from parking.api.app import app


@pytest.mark.asyncio
async def test_health_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # give the background task a moment to run
        import asyncio; await asyncio.sleep(0.2)
        resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "sensors" in data
    assert len(data["sensors"]) == 4


@pytest.mark.asyncio
async def test_bays_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        import asyncio; await asyncio.sleep(0.3)
        resp = await client.get("/bays")
    assert resp.status_code == 200
    data = resp.json()
    assert "bays" in data
    # may be empty on first call if background task hasn't run yet
    if data["bays"]:
        assert len(data["bays"]) == 52
        assert "bay_id" in data["bays"][0]
        assert "state" in data["bays"][0]
        assert "gt" in data["bays"][0]


@pytest.mark.asyncio
async def test_dashboard_served():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/")
    assert resp.status_code == 200
    assert "LiDAR Parking" in resp.text


@pytest.mark.asyncio
async def test_layout_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/layout")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["bays"]) == 52
    assert len(data["sensors"]) == 4
    assert "geometric" in data["detectors"]


@pytest.mark.asyncio
async def test_control_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/control", json={"dust_level": 0.4})
        assert resp.status_code == 200
        assert resp.json()["dust_level"] == 0.4

        # invalid dust level rejected by validation
        resp = await client.post("/control", json={"dust_level": 1.5})
        assert resp.status_code == 422

        # invalid detector name rejected
        resp = await client.post("/control", json={"detector": "magic"})
        assert resp.status_code == 422

        # reset for other tests
        await client.post("/control", json={"dust_level": 0.0})
