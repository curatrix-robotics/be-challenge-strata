from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from strata_runtime import ModelEngine
from strata_server.app import create_app


async def _poll_until_done(client: httpx.AsyncClient, job_id: str, timeout: float = 10.0) -> dict:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        resp = await client.get(f"/v1/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in ("completed", "failed", "cancelled"):
            return data
        await asyncio.sleep(0.02)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")


@pytest.mark.asyncio
async def test_healthz_endpoint(tmp_path: Path):
    app = create_app(engine=ModelEngine(latency_scale=0.01), db_path=str(tmp_path / "strata.db"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/healthz")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_job_lifecycle_early_exit_and_idempotency(tmp_path: Path):
    engine = ModelEngine(latency_scale=0.01)
    app = create_app(engine=engine, db_path=str(tmp_path / "strata.db"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {"vertical_id": "stormwatch", "stream_id": "contract-s1", "total_chunks": 32}
        r1 = await client.post("/v1/jobs", json=payload, headers={"Idempotency-Key": "idem-1"})
        r2 = await client.post("/v1/jobs", json=payload, headers={"Idempotency-Key": "idem-1"})
        assert r1.status_code in (200, 201, 202)
        assert r2.status_code in (200, 201, 202)
        assert r1.json()["job_id"] == r2.json()["job_id"]

        job_id = r1.json()["job_id"]
        status = await _poll_until_done(client, job_id)
        assert status["status"] == "completed"

        res = await client.get(f"/v1/jobs/{job_id}/result")
        assert res.status_code == 200
        manifest = res.json()
        assert manifest["total_chunks"] == 32
        assert manifest["skipped_chunks"] > 0
        assert manifest["digest_sha256"]
        assert engine.snapshot_stats().oom_errors == 0


@pytest.mark.asyncio
async def test_corrupt_chunk_isolated_from_healthy_siblings(tmp_path: Path):
    engine = ModelEngine(latency_scale=0.01)
    app = create_app(engine=engine, db_path=str(tmp_path / "strata.db"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/v1/jobs",
            json={
                "vertical_id": "maritime_radar",
                "stream_id": "contract-corrupt",
                "total_chunks": 20,
                "corrupt_indices": [3, 14],
            },
        )
        assert resp.status_code in (200, 201, 202)
        job_id = resp.json()["job_id"]
        status = await _poll_until_done(client, job_id)
        assert status["status"] == "completed"

        manifest = (await client.get(f"/v1/jobs/{job_id}/result")).json()
        failed_indices = sorted(f["chunk_index"] for f in manifest["failed_chunks"])
        assert failed_indices == [3, 14]
        assert manifest["processed_chunks"] + manifest["skipped_chunks"] + 2 == 20


@pytest.mark.asyncio
async def test_register_custom_vertical_and_run_job(tmp_path: Path):
    engine = ModelEngine(latency_scale=0.01)
    app = create_app(engine=engine, db_path=str(tmp_path / "strata.db"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        reg = await client.post(
            "/v1/verticals",
            json={
                "vertical_id": "glacier_watch",
                "description": "Custom vertical",
                "priority": "HIGH",
                "sla_p95_seconds": 3.0,
                "stages": [
                    {"stage_name": "triage", "model_id": "fast_triage", "filter_below": 0.55},
                    {"stage_name": "classify", "model_id": "spectral_classifier"},
                ],
            },
        )
        assert reg.status_code in (200, 201)

        job_resp = await client.post(
            "/v1/jobs",
            json={"vertical_id": "glacier_watch", "stream_id": "glacier-test", "total_chunks": 16},
        )
        assert job_resp.status_code in (200, 201, 202)
        status = await _poll_until_done(client, job_resp.json()["job_id"])
        assert status["status"] == "completed"
