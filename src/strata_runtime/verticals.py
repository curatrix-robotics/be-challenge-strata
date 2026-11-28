from __future__ import annotations

from .types import ComputeClass, ModelSpec, Priority, StageSpec, VerticalProfile

MODEL_CATALOG: dict[str, ModelSpec] = {
    "fast_triage": ModelSpec(
        model_id="fast_triage",
        compute_class=ComputeClass.CPU,
        vram_mb=0,
        max_batch_size=32,
        base_latency_ms=2.0,
        per_item_latency_ms=0.5,
        cold_load_ms=0.0,
    ),
    "storm_cell_detector": ModelSpec(
        model_id="storm_cell_detector",
        compute_class=ComputeClass.GPU,
        vram_mb=1536,
        max_batch_size=16,
        base_latency_ms=34.0,
        per_item_latency_ms=1.8,
        cold_load_ms=220.0,
    ),
    "vessel_detector": ModelSpec(
        model_id="vessel_detector",
        compute_class=ComputeClass.GPU,
        vram_mb=1536,
        max_batch_size=16,
        base_latency_ms=38.0,
        per_item_latency_ms=2.0,
        cold_load_ms=240.0,
    ),
    "thermal_fault_detector": ModelSpec(
        model_id="thermal_fault_detector",
        compute_class=ComputeClass.GPU,
        vram_mb=1792,
        max_batch_size=16,
        base_latency_ms=42.0,
        per_item_latency_ms=2.2,
        cold_load_ms=260.0,
    ),
    "spectral_classifier": ModelSpec(
        model_id="spectral_classifier",
        compute_class=ComputeClass.GPU,
        vram_mb=1280,
        max_batch_size=16,
        base_latency_ms=30.0,
        per_item_latency_ms=1.6,
        cold_load_ms=200.0,
    ),
    "anomaly_verifier": ModelSpec(
        model_id="anomaly_verifier",
        compute_class=ComputeClass.GPU,
        vram_mb=1536,
        max_batch_size=8,
        base_latency_ms=44.0,
        per_item_latency_ms=3.2,
        cold_load_ms=260.0,
    ),
}

DEFAULT_VERTICALS: dict[str, VerticalProfile] = {
    "stormwatch": VerticalProfile(
        vertical_id="stormwatch",
        description="Interactive severe-weather radar & lightning cell detection",
        priority=Priority.HIGH,
        sla_p95_seconds=2.5,
        stages=(
            StageSpec(stage_name="triage", model_id="fast_triage", filter_below=0.55),
            StageSpec(
                stage_name="detect",
                model_id="storm_cell_detector",
                escalate_range=(0.45, 0.62),
                escalation_model_id="anomaly_verifier",
            ),
        ),
    ),
    "maritime_radar": VerticalProfile(
        vertical_id="maritime_radar",
        description="Coastal AIS & radar vessel corridor monitoring",
        priority=Priority.NORMAL,
        sla_p95_seconds=5.0,
        stages=(
            StageSpec(stage_name="triage", model_id="fast_triage", filter_below=0.55),
            StageSpec(
                stage_name="detect",
                model_id="vessel_detector",
                escalate_range=(0.42, 0.60),
                escalation_model_id="anomaly_verifier",
            ),
        ),
    ),
    "grid_telemetry": VerticalProfile(
        vertical_id="grid_telemetry",
        description="Bulk substation thermal corridor sweeps",
        priority=Priority.BULK,
        sla_p95_seconds=15.0,
        stages=(
            StageSpec(stage_name="triage", model_id="fast_triage", filter_below=0.58),
            StageSpec(stage_name="detect", model_id="thermal_fault_detector"),
        ),
    ),
    "acoustic_array": VerticalProfile(
        vertical_id="acoustic_array",
        description="Low-latency marine & perimeter hydrophone event classification",
        priority=Priority.HIGH,
        sla_p95_seconds=2.5,
        stages=(
            StageSpec(stage_name="triage", model_id="fast_triage", filter_below=0.55),
            StageSpec(stage_name="classify", model_id="spectral_classifier"),
        ),
    ),
}


def validate_vertical_profile(profile: VerticalProfile) -> None:
    if not profile.vertical_id or not profile.vertical_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"Invalid vertical_id: {profile.vertical_id!r}")
    if not profile.stages:
        raise ValueError(f"Vertical {profile.vertical_id!r} must declare at least one stage")
    seen_stages: set[str] = set()
    for stage in profile.stages:
        if stage.stage_name in seen_stages:
            raise ValueError(f"Duplicate stage_name {stage.stage_name!r}")
        seen_stages.add(stage.stage_name)
        if stage.model_id not in MODEL_CATALOG:
            raise ValueError(f"Unknown model_id: {stage.model_id!r}")
        if stage.escalation_model_id and stage.escalation_model_id not in MODEL_CATALOG:
            raise ValueError(f"Unknown escalation_model_id: {stage.escalation_model_id!r}")
