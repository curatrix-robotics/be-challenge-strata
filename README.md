# Strata — Senior ML Backend & Scaling Engineering Challenge

Welcome! **Strata** is a multi-vertical ML stream processing backend. Incoming sensor and broadcast streams arrive across several product verticals (`stormwatch`, `maritime_radar`, `grid_telemetry`, `acoustic_array`), each defining its own multi-stage inference DAG, priority tier, and latency SLA.

We provide a **read-only simulated ML accelerator runtime** (`strata_runtime`), an **end-to-end scaling benchmark CLI** (`strata-bench`), and a minimal FastAPI stub (`strata_server`). Your mission is to design and build the backend orchestration, batching, resource scheduling, persistence, and scaling layer.

---

## Timebox & Scope

**Timebox:** ~4–6 hours. Optimize for **clean systems architecture, real throughput/tail-latency scaling, crash resilience, and clear trade-offs**—not deep ML math or UI work.

> **Rules:**
> - **Do not modify `src/strata_runtime/` or `src/strata_bench/`** — treat them as external libraries and the benchmark harness.
> - You may add any standard Python packages you want (e.g., `aiosqlite`, `sqlalchemy`, `redis`, etc.), as long as the server runs cleanly locally via `uv run strata-server` (or clearly documented single-command startup) with zero mandatory cloud accounts.
> - Keep `create_app(engine=..., db_path=...)` working so `pytest` can inject custom engines and temporary DB paths.

---

## Getting Started

```bash
uv sync --extra dev
uv run pytest
```

To run the server and benchmark harness:

```bash
# Terminal 1
uv run strata-server

# Terminal 2
uv run strata-bench --base-url http://127.0.0.1:8000 --scenario all
```

---

## Understanding the Provided Runtime Physics (`src/strata_runtime/`)

Read `src/strata_runtime/model_engine.py`, `verticals.py`, and `stream_store.py` carefully—your architecture must work **with** these real-world constraints:

1. **Tight Accelerator VRAM Budget (`MAX_VRAM_MB = 4096`)**:
   - The 5 GPU models total **7,680 MB** of VRAM—you **cannot** hold all models resident at once (`AcceleratorOOMError`).
   - Cold-loading a GPU model costs **200–260ms**. Naive load/unload per request causes severe model thrashing.
2. **Strong Batch-Efficiency Curve**:
   - GPU inference has high fixed overhead (~30–44ms) and tiny per-item cost (~1.6–3.2ms) up to `max_batch_size` (`8–16`).
   - Running `batch_size=1` yields ~25 chunks/sec; dynamic micro-batching yields **~200+ chunks/sec** (~8–10x speedup).
3. **Blocking Compute Calls**:
   - `ModelEngine.infer_batch()` is **synchronous** and shares limited GPU concurrency slots (`max_gpu_concurrency=2`). Calling it directly on the asyncio event loop will stall HTTP requests and heartbeats.
4. **Adaptive Early-Exit & Confidence Escalation**:
   - Stage 1 (`fast_triage`, CPU-only) filters out ~55% of quiet chunks (`score < filter_below`). Filtered chunks must **not** be sent to downstream GPU stages.
   - Some verticals declare an `escalate_range` + `escalation_model_id` (`anomaly_verifier`)—only borderline chunks falling inside `escalate_range` should be routed through the escalation model.
5. **Streaming Payloads & Repeated Content**:
   - `iter_stream_chunks()` lazily yields 64 KiB chunks. Materializing dozens of concurrent streams into RAM wastes memory—stream and process in **bounded windows with backpressure**.
   - ~15% of chunks share an identical `content_hash` across recurring static frames (ripe for content-hash inference caching / in-flight deduplication).
6. **Realistic Fault Modes**:
   - **Transient faults (`TransientInferenceError`)**: Retryable with bounded exponential backoff.
   - **Corrupt chunks (`CorruptChunkError(bad_indices=[...])`)**: Permanent failures. If 1 chunk inside a batch of 16 is corrupt, you must **isolate the bad chunk** and still complete the other 15 healthy siblings cleanly!

---

## Core Engineering Requirements

### 1. Multi-Vertical Orchestration & Extensibility
- Execute any `VerticalProfile` declaratively from its `stages` list (triage filtering, primary GPU detection, optional borderline escalation, deterministic stitched output via `build_deterministic_manifest`).
- Support listing (`GET /v1/verticals`) and dynamically registering new vertical profiles at runtime (`POST /v1/verticals`) using `validate_vertical_profile`—without hardcoding vertical-specific control flow.

### 2. Scaling: Dynamic Batching, VRAM Pool & Backpressure
- **Dynamic micro-batching**: Coalesce eligible chunks across concurrent jobs targeting the same `model_id` (bounded by `max_batch_size` and a short batch-formation window) and demultiplex results cleanly back to each job/chunk.
- **VRAM-aware model scheduling**: Avoid `AcceleratorOOMError` (0 OOMs under load) and minimize cold-load thrashing (e.g., LRU eviction + batch-affinity draining of resident models).
- **Per-vertical priority & noisy-neighbor isolation**: `HIGH` priority verticals (`stormwatch`, `acoustic_array`) must maintain low p95 latency even while `BULK` (`grid_telemetry`) floods the server—while still preventing indefinite bulk starvation.
- **Bounded memory & backpressure**: Bound in-flight chunks/queues; reject excess intake cleanly with `HTTP 429` + `Retry-After` header rather than growing queues or RAM unboundedly.

### 3. Resilience: Idempotency, Checkpointing, Crash Recovery & Horizontal Scaling
- **Idempotent job submission**: Concurrent or repeated `POST /v1/jobs` requests with the same `Idempotency-Key` must return the **exact same `job_id`** and never run duplicate jobs.
- **Durable checkpointing & restart recovery**: Persist job state and completed chunk/stage checkpoints in `db_path` (e.g., SQLite in WAL mode). If the server/worker crashes mid-job and restarts against the same `db_path`, in-flight jobs must **resume from completed checkpoints** without re-running already-persisted GPU inference work, producing the exact deterministic `digest_sha256`.
- **Graceful cancellation**: `POST /v1/jobs/{job_id}/cancel` stops scheduling further work for that job and transitions it to `cancelled`.
- **Fault isolation**: Retry `TransientInferenceError` with bounded backoff; isolate `CorruptChunkError` per chunk and record failures in the manifest's `failed_chunks` without failing the job or poisoning batch siblings.
- **Horizontal worker readiness**: Structure your job/chunk claiming (e.g., lease + heartbeat columns in SQLite/DB, wired into `strata-worker` or multi-worker mode) so multiple worker processes can scale throughput horizontally without double-processing chunks.

### 4. Observability (`GET /v1/metrics`)
Expose structured JSON metrics containing:
- `"engine"`: `engine.snapshot_stats().to_dict()` (required by `strata-bench`)
- `"jobs"`: counts by status (`queued`, `running`, `completed`, `failed`, `cancelled`), queue depth, checkpoint/cache hits, `429` rejected count
- `"verticals"`: per-vertical throughput and latency percentiles (p50/p95)

---

## API Contract Summary

| Endpoint | Purpose | Expected Response Shape |
| :--- | :--- | :--- |
| `GET /healthz` | Liveness probe | `{"status": "ok", ...}` |
| `GET /v1/verticals` | List available vertical profiles | `{"verticals": [...]}` |
| `POST /v1/verticals` | Register new vertical profile | `201` with registered profile (`400`/`422` on invalid, `409` on duplicate) |
| `POST /v1/jobs` | Enqueue job (optional `Idempotency-Key` header) | `202` (or `200` on idempotent replay) `{"job_id": "...", "status": "...", "vertical_id": "..."}` or `429` with `Retry-After` |
| `GET /v1/jobs/{job_id}` | Poll job progress | `{"job_id": "...", "vertical_id": "...", "status": "queued\|running\|completed\|failed\|cancelled", "total_chunks": N, "completed_chunks": M, ...}` |
| `GET /v1/jobs/{job_id}/result` | Fetch stitched manifest once completed | Output of `build_deterministic_manifest(...)` (`409` if not completed yet) |
| `POST /v1/jobs/{job_id}/cancel` | Cancel an active/queued job | `{"job_id": "...", "status": "cancelled"}` |
| `GET /v1/metrics` | Engine & server metrics | `{"engine": {...}, "jobs": {...}, "verticals": {...}}` |

---

## How to Submit

1. Create a new branch from `main` (e.g. `git checkout -b solution/<your-name>`). Please do not push directly to `main`.
2. Implement your solution in `src/strata_server/` and expand test coverage in `tests/`.
3. Push your branch and **open a Pull Request against `main`**.
4. Include a brief architectural summary + your `strata-bench` scorecard output in the PR description (or in `ARCHITECTURE.md`), covering:
   - Your scheduling, dynamic batching, and VRAM management strategy
   - How you guarantee multi-vertical SLA isolation & bounded memory
   - Your checkpointing, crash recovery, and horizontal worker-scaling model
   - Key trade-offs you made within the 4–6 hour timebox

### Submission Checklist

- All tests pass (`uv run pytest`)
- `uv run strata-bench --scenario all` passes all checks against your running server
- `src/strata_runtime/` and `src/strata_bench/` remain unmodified
- Pull Request opened against `main` with architecture notes and benchmark output
