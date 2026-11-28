from __future__ import annotations

import pytest

from strata_runtime import (
    DEFAULT_VERTICALS,
    AcceleratorOOMError,
    CorruptChunkError,
    ModelEngine,
    ModelNotLoadedError,
    build_deterministic_manifest,
    iter_stream_chunks,
)


def test_stream_store_is_deterministic_and_lazy():
    chunks_a = list(iter_stream_chunks("demo-stream", 10, chunk_bytes=2048))
    chunks_b = list(iter_stream_chunks("demo-stream", 10, chunk_bytes=2048))
    assert len(chunks_a) == 10
    assert [c.content_hash for c in chunks_a] == [c.content_hash for c in chunks_b]
    assert len(chunks_a[0].payload) == 2048


def test_model_engine_enforces_vram_budget_and_explicit_loading():
    engine = ModelEngine(max_vram_mb=3200, latency_scale=0.01)
    chunks = list(iter_stream_chunks("vram-test", 4, chunk_bytes=1024))

    # CPU triage works without VRAM loading
    triage = engine.infer_batch("fast_triage", chunks)
    assert len(triage) == 4

    # GPU model must be loaded first
    with pytest.raises(ModelNotLoadedError):
        engine.infer_batch("storm_cell_detector", chunks)

    assert engine.load_model("storm_cell_detector") is True  # 1536 MB
    assert engine.load_model("vessel_detector") is True  # +1536 MB = 3072 MB

    # Third GPU model exceeds 3200 MB budget
    with pytest.raises(AcceleratorOOMError):
        engine.load_model("thermal_fault_detector")

    # Unloading frees VRAM cleanly
    assert engine.unload_model("vessel_detector") is True
    assert engine.load_model("spectral_classifier") is True  # 1536 + 1280 = 2816 MB
    out = engine.infer_batch("spectral_classifier", chunks)
    assert len(out) == 4


def test_model_engine_reports_corrupt_batch_indices():
    engine = ModelEngine(latency_scale=0.01)
    chunks = list(iter_stream_chunks("corrupt-test", 6, chunk_bytes=1024, corrupt_indices={2, 5}))
    with pytest.raises(CorruptChunkError) as exc_info:
        engine.infer_batch("fast_triage", chunks)
    assert exc_info.value.bad_indices == [2, 5]


def test_deterministic_manifest_is_order_independent():
    det_a = [
        {"chunk_index": 3, "model_id": "storm_cell_detector", "score": 0.81, "labels": ["supercell"]},
        {"chunk_index": 1, "model_id": "storm_cell_detector", "score": 0.72, "labels": ["hail_core"]},
    ]
    det_b = list(reversed(det_a))
    m1 = build_deterministic_manifest(
        job_id="j1",
        vertical_id="stormwatch",
        stream_id="s1",
        total_chunks=10,
        processed_chunks=2,
        skipped_chunks=8,
        detections=det_a,
    )
    m2 = build_deterministic_manifest(
        job_id="j2",
        vertical_id="stormwatch",
        stream_id="s1",
        total_chunks=10,
        processed_chunks=2,
        skipped_chunks=8,
        detections=det_b,
    )
    assert m1["digest_sha256"] == m2["digest_sha256"]
    assert set(DEFAULT_VERTICALS.keys()) == {
        "stormwatch",
        "maritime_radar",
        "grid_telemetry",
        "acoustic_array",
    }
