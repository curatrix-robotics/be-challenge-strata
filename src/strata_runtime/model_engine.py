from __future__ import annotations

import hashlib
import os
import threading
import time
from collections.abc import Sequence

from .types import ChunkRecord, ComputeClass, EngineStats, InferenceOutput, ModelSpec
from .verticals import MODEL_CATALOG


class AcceleratorOOMError(RuntimeError):
    """Raised when loading a GPU model would exceed the accelerator VRAM budget."""


class ModelNotLoadedError(RuntimeError):
    """Raised when attempting to infer with a GPU model that is not loaded in VRAM."""


class BatchSizeExceededError(ValueError):
    """Raised when a batch exceeds the model's max_batch_size."""


class TransientInferenceError(RuntimeError):
    """Simulates a retryable accelerator timeout / transient device glitch."""


class CorruptChunkError(ValueError):
    """Raised when one or more chunks in a batch are permanently corrupt."""

    def __init__(self, bad_indices: list[int], message: str | None = None) -> None:
        self.bad_indices = bad_indices
        super().__init__(message or f"Corrupt chunks at batch positions: {bad_indices}")


class ModelEngine:
    """
    Simulated multi-model ML accelerator runtime.

    Models realistic production serving constraints:
      - Strict VRAM budget across GPU models (total catalog VRAM > budget).
      - Cold-load latency penalty when swapping GPU models.
      - Strong throughput speedup from batching (high fixed overhead, low per-item cost).
      - Limited concurrent GPU execution slots.
      - Deterministic transient faults (retryable) and corrupt chunks (permanent).
    """

    def __init__(
        self,
        *,
        max_vram_mb: int | None = None,
        max_gpu_concurrency: int = 2,
        latency_scale: float | None = None,
        transient_error_modulo: int = 0,
    ) -> None:
        self.max_vram_mb = (
            max_vram_mb
            if max_vram_mb is not None
            else int(os.environ.get("STRATA_MAX_VRAM_MB", "4096"))
        )
        self.latency_scale = (
            latency_scale
            if latency_scale is not None
            else float(os.environ.get("STRATA_LATENCY_SCALE", "1.0"))
        )
        self.transient_error_modulo = transient_error_modulo

        self._lock = threading.Lock()
        self._gpu_semaphore = threading.Semaphore(max_gpu_concurrency)
        self._loaded_models: dict[str, ModelSpec] = {}
        self._attempt_counter: dict[tuple[str, str], int] = {}

        # Telemetry counters
        self._total_batches = 0
        self._total_chunks = 0
        self._gpu_batches = 0
        self._gpu_chunks = 0
        self._cold_loads = 0
        self._evictions = 0
        self._oom_errors = 0
        self._transient_errors = 0
        self._corrupt_errors = 0

    def get_model_spec(self, model_id: str) -> ModelSpec:
        if model_id not in MODEL_CATALOG:
            raise KeyError(f"Unknown model_id: {model_id!r}")
        return MODEL_CATALOG[model_id]

    @property
    def used_vram_mb(self) -> int:
        with self._lock:
            return sum(m.vram_mb for m in self._loaded_models.values())

    @property
    def loaded_models(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._loaded_models.keys())

    def load_model(self, model_id: str) -> bool:
        """
        Loads a model into accelerator VRAM. Returns True if a cold load occurred,
        False if already resident or CPU-only. Raises AcceleratorOOMError if
        loading would exceed `max_vram_mb`.
        """
        spec = self.get_model_spec(model_id)
        if spec.compute_class == ComputeClass.CPU:
            return False

        with self._lock:
            if model_id in self._loaded_models:
                return False
            current_vram = sum(m.vram_mb for m in self._loaded_models.values())
            if current_vram + spec.vram_mb > self.max_vram_mb:
                self._oom_errors += 1
                raise AcceleratorOOMError(
                    f"Cannot load {model_id} ({spec.vram_mb} MB): "
                    f"{current_vram}/{self.max_vram_mb} MB already in use by "
                    f"{sorted(self._loaded_models.keys())}"
                )
            self._loaded_models[model_id] = spec
            self._cold_loads += 1

        # Simulate model weight transfer into GPU memory
        time.sleep((spec.cold_load_ms / 1000.0) * self.latency_scale)
        return True

    def unload_model(self, model_id: str) -> bool:
        """Evicts a model from accelerator VRAM. Returns True if it was loaded."""
        with self._lock:
            if model_id in self._loaded_models:
                del self._loaded_models[model_id]
                self._evictions += 1
                return True
            return False

    def infer_batch(
        self,
        model_id: str,
        chunks: Sequence[ChunkRecord],
        *,
        auto_load: bool = False,
    ) -> list[InferenceOutput]:
        """
        Executes synchronous batched inference on a sequence of ChunkRecords.

        Note: This call performs blocking sleep/compute and acquires GPU slots.
        Async callers must offload it appropriately rather than blocking an event loop.
        """
        if not chunks:
            return []

        spec = self.get_model_spec(model_id)
        if len(chunks) > spec.max_batch_size:
            raise BatchSizeExceededError(
                f"Batch of {len(chunks)} exceeds max_batch_size={spec.max_batch_size} for {model_id}"
            )

        if spec.compute_class == ComputeClass.GPU:
            if auto_load:
                self.load_model(model_id)
            else:
                with self._lock:
                    if model_id not in self._loaded_models:
                        raise ModelNotLoadedError(
                            f"GPU model {model_id!r} is not loaded in VRAM. Call load_model() first."
                        )

        bad_indices = [i for i, ch in enumerate(chunks) if ch.metadata.get("corrupt")]
        if bad_indices:
            with self._lock:
                self._corrupt_errors += len(bad_indices)
            raise CorruptChunkError(bad_indices)

        # Deterministic transient failure injection (first attempt only for matching keys)
        if self.transient_error_modulo > 0 and spec.compute_class == ComputeClass.GPU:
            first_key = (model_id, chunks[0].content_hash)
            with self._lock:
                seen = self._attempt_counter.get(first_key, 0)
                self._attempt_counter[first_key] = seen + 1
            hash_int = int(chunks[0].content_hash[:8], 16)
            if seen == 0 and (hash_int % self.transient_error_modulo == 0):
                with self._lock:
                    self._transient_errors += 1
                raise TransientInferenceError(
                    f"Transient accelerator fault on {model_id} (retryable)"
                )

        delay_ms = spec.base_latency_ms + spec.per_item_latency_ms * len(chunks)
        delay_sec = (delay_ms / 1000.0) * self.latency_scale

        if spec.compute_class == ComputeClass.GPU:
            with self._gpu_semaphore:
                time.sleep(delay_sec)
        else:
            time.sleep(delay_sec)

        outputs = [self._score_chunk(model_id, ch) for ch in chunks]

        with self._lock:
            self._total_batches += 1
            self._total_chunks += len(chunks)
            if spec.compute_class == ComputeClass.GPU:
                self._gpu_batches += 1
                self._gpu_chunks += len(chunks)

        return outputs

    def _score_chunk(self, model_id: str, chunk: ChunkRecord) -> InferenceOutput:
        h = hashlib.sha256(f"{model_id}:{chunk.content_hash}".encode()).digest()
        # Deterministic score in [0.0, 1.0)
        raw = int.from_bytes(h[:4], "big") / 0xFFFFFFFF
        score = round(raw, 4)

        if model_id == "fast_triage":
            # ~55-60% of chunks score below 0.55 and can be skipped downstream
            keep = score >= 0.55
            labels = ("signal_active",) if keep else ("quiet",)
            return InferenceOutput(
                chunk_index=chunk.chunk_index,
                content_hash=chunk.content_hash,
                model_id=model_id,
                score=score,
                keep=keep,
                labels=labels,
                escalate=False,
            )

        label_map = {
            "storm_cell_detector": ("supercell", "hail_core", "shear_band"),
            "vessel_detector": ("cargo_vessel", "trawler", "dark_ais_target"),
            "thermal_fault_detector": ("hotspot_transformer", "bushing_overheat", "line_sag"),
            "spectral_classifier": ("cavitation_pulse", "propeller_harmonic", "ambient_surge"),
            "anomaly_verifier": ("verified_anomaly", "benign_artifact", "uncertain_edge"),
        }
        candidates = label_map.get(model_id, ("event",))
        chosen = (candidates[h[4] % len(candidates)],) if score >= 0.4 else ()
        escalate = 0.45 <= score <= 0.62 and model_id != "anomaly_verifier"

        return InferenceOutput(
            chunk_index=chunk.chunk_index,
            content_hash=chunk.content_hash,
            model_id=model_id,
            score=score,
            keep=score >= 0.4,
            labels=chosen,
            escalate=escalate,
        )

    def snapshot_stats(self) -> EngineStats:
        with self._lock:
            avg_gpu = (self._gpu_chunks / self._gpu_batches) if self._gpu_batches > 0 else 0.0
            return EngineStats(
                total_batches=self._total_batches,
                total_chunks_inferred=self._total_chunks,
                gpu_batches=self._gpu_batches,
                gpu_chunks_inferred=self._gpu_chunks,
                avg_gpu_batch_size=avg_gpu,
                cold_loads=self._cold_loads,
                evictions=self._evictions,
                oom_errors=self._oom_errors,
                transient_errors=self._transient_errors,
                corrupt_errors=self._corrupt_errors,
                loaded_models=tuple(sorted(self._loaded_models.keys())),
                used_vram_mb=sum(m.vram_mb for m in self._loaded_models.values()),
                max_vram_mb=self.max_vram_mb,
            )
