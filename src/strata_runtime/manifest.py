from __future__ import annotations

import hashlib
import json
from typing import Any


def build_deterministic_manifest(
    *,
    job_id: str,
    vertical_id: str,
    stream_id: str,
    total_chunks: int,
    processed_chunks: int,
    skipped_chunks: int,
    detections: list[dict[str, Any]],
    failed_chunks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Canonicalizes stage outputs into a deterministic, checksummed manifest.
    Results are sorted by (chunk_index, model_id) so out-of-order parallel
    workers produce byte-identical manifests.
    """
    ordered_detections = sorted(
        detections,
        key=lambda d: (int(d["chunk_index"]), str(d.get("model_id", ""))),
    )
    ordered_failures = sorted(
        failed_chunks or [],
        key=lambda f: int(f["chunk_index"]),
    )

    canonical_payload = {
        "vertical_id": vertical_id,
        "stream_id": stream_id,
        "total_chunks": total_chunks,
        "processed_chunks": processed_chunks,
        "skipped_chunks": skipped_chunks,
        "detections": ordered_detections,
        "failed_chunks": ordered_failures,
    }
    encoded = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()

    return {
        "job_id": job_id,
        **canonical_payload,
        "digest_sha256": digest,
    }
