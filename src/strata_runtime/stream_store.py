from __future__ import annotations

import hashlib
from collections.abc import Iterator

from .types import ChunkRecord

DEFAULT_CHUNK_BYTES = 65_536  # 64 KiB per chunk


def _deterministic_bytes(seed_key: str, size: int) -> bytes:
    """Produces deterministic pseudo-random bytes without external dependencies."""
    digest = hashlib.blake2b(seed_key.encode("utf-8"), digest_size=64).digest()
    repeats = (size // len(digest)) + 1
    return (digest * repeats)[:size]


def iter_stream_chunks(
    stream_id: str,
    total_chunks: int,
    *,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    corrupt_indices: set[int] | None = None,
    duplicate_bucket_count: int | None = None,
) -> Iterator[ChunkRecord]:
    """
    Lazily yields ChunkRecord instances for a stream.

    Designed for bounded-memory streaming: callers should consume chunks in
    bounded windows rather than materializing entire streams into RAM.

    If `duplicate_bucket_count` is set (or by default for ~15% of chunks),
    some chunks intentionally share an identical `content_hash` across chunks
    or streams to reflect repeated/static frames in real sensor feeds.
    """
    corrupt = corrupt_indices or set()
    for idx in range(total_chunks):
        is_corrupt = idx in corrupt

        if not is_corrupt and duplicate_bucket_count and (idx % 7 == 0):
            # Shared content across recurring quiet/static signatures
            bucket = idx % duplicate_bucket_count
            seed_key = f"shared-static-bucket:{bucket}"
        elif not is_corrupt and duplicate_bucket_count is None and (idx % 7 == 0):
            bucket = idx % 12
            seed_key = f"shared-static-bucket:{bucket}"
        else:
            seed_key = f"{stream_id}:{idx}"

        payload = _deterministic_bytes(seed_key, chunk_bytes)
        content_hash = hashlib.sha256(payload).hexdigest()[:24]

        yield ChunkRecord(
            stream_id=stream_id,
            chunk_index=idx,
            total_chunks=total_chunks,
            content_hash=content_hash,
            payload=payload,
            metadata={"corrupt": is_corrupt},
        )
