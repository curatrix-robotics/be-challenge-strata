from __future__ import annotations

from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from strata_runtime import DEFAULT_VERTICALS, ModelEngine

# ---------------------------------------------------------------------------
# API Schemas (keep these contracts intact for tests and strata-bench)
# ---------------------------------------------------------------------------


class CreateJobRequest(BaseModel):
    vertical_id: str
    stream_id: str
    total_chunks: int = Field(ge=1, le=5000)
    chunk_bytes: int = Field(default=65_536, ge=1024, le=1_048_576)
    corrupt_indices: list[int] = Field(default_factory=list)


class StageSpecPayload(BaseModel):
    stage_name: str
    model_id: str
    filter_below: float | None = None
    escalate_range: tuple[float, float] | None = None
    escalation_model_id: str | None = None


class RegisterVerticalRequest(BaseModel):
    vertical_id: str
    description: str = ""
    priority: Literal["HIGH", "NORMAL", "BULK"] = "NORMAL"
    sla_p95_seconds: float = Field(default=5.0, gt=0)
    stages: list[StageSpecPayload] = Field(min_length=1)


# ---------------------------------------------------------------------------
# Starter Application Factory (Greenfield Stub)
# ---------------------------------------------------------------------------


def create_app(*, engine: ModelEngine | None = None, db_path: str | None = None) -> FastAPI:
    """
    Application factory used by tests and `strata-server`.

    Replace the 501 stubs below with your multi-vertical pipeline orchestrator,
    dynamic batcher, VRAM-aware model pool, checkpoint store, and metrics.
    """
    _engine = engine or ModelEngine()
    _db_path = db_path or "strata.db"

    app = FastAPI(title="Strata ML Pipeline Server", version="0.1.0")
    app.state.engine = _engine
    app.state.db_path = _db_path

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"status": "ok", "verticals": sorted(DEFAULT_VERTICALS.keys())}

    @app.get("/v1/verticals")
    async def list_verticals() -> dict[str, Any]:
        raise HTTPException(status_code=501, detail="Not implemented yet")

    @app.post("/v1/verticals", status_code=201)
    async def register_vertical(body: RegisterVerticalRequest) -> dict[str, Any]:
        raise HTTPException(status_code=501, detail="Not implemented yet")

    @app.post("/v1/jobs", status_code=202)
    async def create_job(
        body: CreateJobRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        raise HTTPException(status_code=501, detail="Not implemented yet")

    @app.get("/v1/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        raise HTTPException(status_code=501, detail="Not implemented yet")

    @app.get("/v1/jobs/{job_id}/result")
    async def get_job_result(job_id: str) -> dict[str, Any]:
        raise HTTPException(status_code=501, detail="Not implemented yet")

    @app.post("/v1/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> dict[str, Any]:
        raise HTTPException(status_code=501, detail="Not implemented yet")

    @app.get("/v1/metrics")
    async def get_metrics() -> dict[str, Any]:
        return {
            "engine": _engine.snapshot_stats().to_dict(),
            "jobs": {},
            "verticals": {},
        }

    return app


app = create_app()


def main() -> None:
    uvicorn.run("strata_server.app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
