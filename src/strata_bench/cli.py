from __future__ import annotations

import argparse
import asyncio
import math
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((p / 100.0) * len(ordered)) - 1))
    return ordered[idx]


async def _submit_and_wait(
    client: httpx.AsyncClient,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_sec: float = 45.0,
) -> tuple[str, dict[str, Any], dict[str, Any], float]:
    t0 = time.perf_counter()
    # Retry cleanly on 429 backpressure honoring Retry-After
    while True:
        resp = await client.post("/v1/jobs", json=payload, headers=headers)
        if resp.status_code == 429:
            retry_after = float(resp.headers.get("Retry-After", "0.2"))
            await asyncio.sleep(min(retry_after, 1.0))
            if time.perf_counter() - t0 > timeout_sec:
                raise TimeoutError(f"Timed out retrying 429 for {payload}")
            continue
        resp.raise_for_status()
        job = resp.json()
        break

    job_id = job["job_id"]
    while True:
        if time.perf_counter() - t0 > timeout_sec:
            raise TimeoutError(f"Job {job_id} did not finish within {timeout_sec}s")
        st_resp = await client.get(f"/v1/jobs/{job_id}")
        st_resp.raise_for_status()
        status_doc = st_resp.json()
        if status_doc["status"] in ("completed", "failed", "cancelled"):
            elapsed = time.perf_counter() - t0
            result_doc: dict[str, Any] = {}
            if status_doc["status"] == "completed":
                res_resp = await client.get(f"/v1/jobs/{job_id}/result")
                res_resp.raise_for_status()
                result_doc = res_resp.json()
            return job_id, status_doc, result_doc, elapsed
        await asyncio.sleep(0.05)


async def run_throughput_scenario(client: httpx.AsyncClient) -> list[CheckResult]:
    checks: list[CheckResult] = []
    before_metrics = (await client.get("/v1/metrics")).json()

    verticals = ["stormwatch", "maritime_radar", "grid_telemetry", "acoustic_array"]
    jobs_payload = [
        {
            "vertical_id": verticals[i % len(verticals)],
            "stream_id": f"bench-tp-{i}",
            "total_chunks": 64,
        }
        for i in range(28)
    ]

    t0 = time.perf_counter()
    results = await asyncio.gather(*[_submit_and_wait(client, p) for p in jobs_payload])
    wall_sec = time.perf_counter() - t0

    completed = sum(1 for _, st, _, _ in results if st["status"] == "completed")
    total_chunks = sum(p["total_chunks"] for p in jobs_payload)
    throughput = total_chunks / max(wall_sec, 0.001)

    after_metrics = (await client.get("/v1/metrics")).json()
    engine = after_metrics.get("engine", {})
    oom_delta = engine.get("oom_errors", 0) - before_metrics.get("engine", {}).get("oom_errors", 0)
    avg_gpu_batch = float(engine.get("avg_gpu_batch_size", 0.0))

    checks.append(
        CheckResult(
            "throughput: all 28 multi-vertical jobs completed",
            completed == len(jobs_payload),
            f"{completed}/{len(jobs_payload)} completed in {wall_sec:.2f}s ({throughput:.1f} chunks/s)",
        )
    )
    checks.append(
        CheckResult(
            "throughput: zero AcceleratorOOMError under VRAM cap",
            oom_delta == 0,
            f"oom_errors delta = {oom_delta} (max_vram_mb={engine.get('max_vram_mb')})",
        )
    )
    checks.append(
        CheckResult(
            "throughput: dynamic GPU batching active (avg_gpu_batch_size >= 4.0)",
            avg_gpu_batch >= 4.0,
            f"avg_gpu_batch_size = {avg_gpu_batch:.2f}",
        )
    )
    checks.append(
        CheckResult(
            "throughput: sustained rate >= 180 chunks/sec",
            throughput >= 180.0,
            f"{throughput:.1f} chunks/sec",
        )
    )
    return checks


async def run_isolation_scenario(client: httpx.AsyncClient) -> list[CheckResult]:
    checks: list[CheckResult] = []

    # Flood with BULK grid_telemetry jobs
    bulk_tasks = [
        asyncio.create_task(
            _submit_and_wait(
                client,
                {
                    "vertical_id": "grid_telemetry",
                    "stream_id": f"bench-bulk-{i}",
                    "total_chunks": 160,
                },
                timeout_sec=60.0,
            )
        )
        for i in range(10)
    ]

    await asyncio.sleep(0.15)

    # Fire interactive HIGH-priority stormwatch jobs while bulk flood is active
    interactive_latencies: list[float] = []
    for i in range(6):
        _, st, _, elapsed = await _submit_and_wait(
            client,
            {
                "vertical_id": "stormwatch",
                "stream_id": f"bench-urgent-{i}",
                "total_chunks": 24,
            },
            timeout_sec=30.0,
        )
        if st["status"] == "completed":
            interactive_latencies.append(elapsed)

    bulk_results = await asyncio.gather(*bulk_tasks)
    bulk_ok = sum(1 for _, st, _, _ in bulk_results if st["status"] == "completed")
    p95 = percentile(interactive_latencies, 95)
    median = statistics.median(interactive_latencies) if interactive_latencies else 999.0

    checks.append(
        CheckResult(
            "isolation: interactive stormwatch p95 <= 3.0s during bulk flood",
            len(interactive_latencies) == 6 and p95 <= 3.0,
            f"median={median:.2f}s p95={p95:.2f}s (completed={len(interactive_latencies)}/6)",
        )
    )
    checks.append(
        CheckResult(
            "isolation: all bulk jobs eventually completed without starvation",
            bulk_ok == len(bulk_results),
            f"{bulk_ok}/{len(bulk_results)} bulk jobs completed",
        )
    )
    return checks


async def run_resilience_scenario(client: httpx.AsyncClient) -> list[CheckResult]:
    checks: list[CheckResult] = []

    # 1. Idempotency check
    idem_key = f"bench-idem-{int(time.time() * 1000)}"
    payload = {"vertical_id": "acoustic_array", "stream_id": "idem-stream-1", "total_chunks": 32}
    r1, r2 = await asyncio.gather(
        client.post("/v1/jobs", json=payload, headers={"Idempotency-Key": idem_key}),
        client.post("/v1/jobs", json=payload, headers={"Idempotency-Key": idem_key}),
    )
    same_id = (
        r1.status_code in (200, 201, 202)
        and r2.status_code in (200, 201, 202)
        and r1.json().get("job_id") == r2.json().get("job_id")
    )
    checks.append(
        CheckResult(
            "resilience: concurrent Idempotency-Key returns single job_id",
            same_id,
            f"r1={r1.status_code}:{r1.json().get('job_id')} r2={r2.status_code}:{r2.json().get('job_id')}",
        )
    )

    # 2. Corrupt chunk isolation (must not poison healthy chunks in the same batch/job)
    _, st, manifest, _ = await _submit_and_wait(
        client,
        {
            "vertical_id": "maritime_radar",
            "stream_id": "corrupt-stream-1",
            "total_chunks": 32,
            "corrupt_indices": [4, 17],
        },
    )
    failed_indices = sorted(f["chunk_index"] for f in manifest.get("failed_chunks", []))
    processed = manifest.get("processed_chunks", 0)
    skipped = manifest.get("skipped_chunks", 0)
    corrupt_ok = (
        st["status"] == "completed"
        and failed_indices == [4, 17]
        and (processed + skipped + len(failed_indices) == 32)
    )
    checks.append(
        CheckResult(
            "resilience: corrupt chunks isolated without failing healthy batch siblings",
            corrupt_ok,
            f"status={st['status']} processed={processed} skipped={skipped} failed={failed_indices}",
        )
    )

    # 3. Deterministic digest check across two independent runs of same stream
    _, _, m_a, _ = await _submit_and_wait(
        client, {"vertical_id": "stormwatch", "stream_id": "det-stream-42", "total_chunks": 40}
    )
    _, _, m_b, _ = await _submit_and_wait(
        client, {"vertical_id": "stormwatch", "stream_id": "det-stream-42", "total_chunks": 40}
    )
    det_ok = bool(m_a.get("digest_sha256")) and m_a.get("digest_sha256") == m_b.get("digest_sha256")
    checks.append(
        CheckResult(
            "resilience: deterministic manifest SHA-256 across parallel runs",
            det_ok,
            f"a={str(m_a.get('digest_sha256'))[:12]} b={str(m_b.get('digest_sha256'))[:12]}",
        )
    )
    return checks


async def run_early_exit_scenario(client: httpx.AsyncClient) -> list[CheckResult]:
    checks: list[CheckResult] = []
    before = (await client.get("/v1/metrics")).json().get("engine", {})
    before_gpu_chunks = before.get("gpu_chunks_inferred", 0)

    _, st, manifest, _ = await _submit_and_wait(
        client,
        {
            "vertical_id": "grid_telemetry",
            "stream_id": "early-exit-stream-1",
            "total_chunks": 100,
        },
    )
    after = (await client.get("/v1/metrics")).json().get("engine", {})
    gpu_delta = after.get("gpu_chunks_inferred", 0) - before_gpu_chunks
    skipped = manifest.get("skipped_chunks", 0)

    checks.append(
        CheckResult(
            "early-exit: triage filters >= 40% quiet chunks before GPU stage",
            st["status"] == "completed" and skipped >= 40 and gpu_delta <= 65,
            f"skipped={skipped}/100 gpu_chunks_inferred_delta={gpu_delta}",
        )
    )

    # Dynamic vertical extensibility
    custom_vertical = {
        "vertical_id": "glacier_watch",
        "description": "Custom registered vertical for ice-shelf fracture monitoring",
        "priority": "NORMAL",
        "sla_p95_seconds": 5.0,
        "stages": [
            {"stage_name": "triage", "model_id": "fast_triage", "filter_below": 0.55},
            {"stage_name": "detect", "model_id": "spectral_classifier"},
        ],
    }
    reg = await client.post("/v1/verticals", json=custom_vertical)
    reg_ok = reg.status_code in (200, 201, 409)
    job_ok = False
    if reg_ok:
        _, cst, cmanifest, _ = await _submit_and_wait(
            client,
            {"vertical_id": "glacier_watch", "stream_id": "glacier-1", "total_chunks": 24},
        )
        job_ok = cst["status"] == "completed" and bool(cmanifest.get("digest_sha256"))

    checks.append(
        CheckResult(
            "extensibility: register and execute new vertical profile at runtime",
            reg_ok and job_ok,
            f"register_status={reg.status_code} job_completed={job_ok}",
        )
    )
    return checks


async def _run(args: argparse.Namespace) -> int:
    async with httpx.AsyncClient(base_url=args.base_url, timeout=30.0) as client:
        try:
            health = await client.get("/healthz")
            health.raise_for_status()
        except httpx.HTTPError as exc:
            print(f"ERROR: Server not reachable at {args.base_url}/healthz ({exc})")
            return 2

        scenarios = {
            "throughput": run_throughput_scenario,
            "isolation": run_isolation_scenario,
            "resilience": run_resilience_scenario,
            "early-exit": run_early_exit_scenario,
        }
        selected = list(scenarios.keys()) if args.scenario == "all" else [args.scenario]

        all_results: list[CheckResult] = []
        for name in selected:
            print(f"\n=== Running scenario: {name} ===")
            try:
                res = await scenarios[name](client)
                all_results.extend(res)
            except (httpx.HTTPError, TimeoutError, ValueError, KeyError) as exc:
                all_results.append(CheckResult(f"{name}: execution", False, f"Error: {exc}"))

    print("\n================ STRATA SCORECARD ================")
    passed = 0
    for r in all_results:
        badge = "PASS" if r.passed else "FAIL"
        if r.passed:
            passed += 1
        print(f"  [{badge}] {r.name}\n         {r.detail}")
    print("==================================================")
    print(f"Result: {passed}/{len(all_results)} checks passed")
    return 0 if passed == len(all_results) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Strata ML Backend Scaling & Chaos Benchmark")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Running Strata server URL")
    parser.add_argument(
        "--scenario",
        default="all",
        choices=["all", "throughput", "isolation", "resilience", "early-exit"],
    )
    args = parser.parse_args()
    sys.exit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
