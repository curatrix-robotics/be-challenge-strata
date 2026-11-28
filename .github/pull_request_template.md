## Architectural Summary

<!-- Briefly describe your pipeline orchestrator, dynamic batcher, VRAM model-pool strategy, vertical priority scheduling, and checkpoint/recovery model. -->

## Scaling & `strata-bench` Scorecard

```text
<!-- Paste output of `uv run strata-bench --scenario all` here -->
```

## Horizontal Scaling & Trade-offs

<!-- Explain how multiple workers coordinate safely, how memory/backpressure is bounded, and what you would refine next with more time. -->

## Verification

- [ ] `uv run pytest` passes (including added unit/integration/crash-recovery tests)
- [ ] `uv run strata-bench --scenario all` passes all checks
- [ ] `src/strata_runtime/` and `src/strata_bench/` are unmodified
