from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any


class Priority(IntEnum):
    HIGH = 1
    NORMAL = 2
    BULK = 3


class ComputeClass(str, Enum):
    CPU = "cpu"
    GPU = "gpu"


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    compute_class: ComputeClass
    vram_mb: int
    max_batch_size: int
    base_latency_ms: float
    per_item_latency_ms: float
    cold_load_ms: float


@dataclass(frozen=True)
class StageSpec:
    stage_name: str
    model_id: str
    # If set, chunks with score < filter_below are dropped before downstream stages
    filter_below: float | None = None
    # If set and score falls inside [low, high], route chunk through escalation_model_id
    escalate_range: tuple[float, float] | None = None
    escalation_model_id: str | None = None


@dataclass(frozen=True)
class VerticalProfile:
    vertical_id: str
    description: str
    priority: Priority
    sla_p95_seconds: float
    stages: tuple[StageSpec, ...]


@dataclass(frozen=True)
class ChunkRecord:
    stream_id: str
    chunk_index: int
    total_chunks: int
    content_hash: str
    payload: bytes
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InferenceOutput:
    chunk_index: int
    content_hash: str
    model_id: str
    score: float
    keep: bool
    labels: tuple[str, ...]
    escalate: bool = False


@dataclass(frozen=True)
class EngineStats:
    total_batches: int
    total_chunks_inferred: int
    gpu_batches: int
    gpu_chunks_inferred: int
    avg_gpu_batch_size: float
    cold_loads: int
    evictions: int
    oom_errors: int
    transient_errors: int
    corrupt_errors: int
    loaded_models: tuple[str, ...]
    used_vram_mb: int
    max_vram_mb: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_batches": self.total_batches,
            "total_chunks_inferred": self.total_chunks_inferred,
            "gpu_batches": self.gpu_batches,
            "gpu_chunks_inferred": self.gpu_chunks_inferred,
            "avg_gpu_batch_size": round(self.avg_gpu_batch_size, 3),
            "cold_loads": self.cold_loads,
            "evictions": self.evictions,
            "oom_errors": self.oom_errors,
            "transient_errors": self.transient_errors,
            "corrupt_errors": self.corrupt_errors,
            "loaded_models": list(self.loaded_models),
            "used_vram_mb": self.used_vram_mb,
            "max_vram_mb": self.max_vram_mb,
        }
