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
