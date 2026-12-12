# Design Overview: Calcite Mill Shard

## 1. Domain Context

In ultrafine calcium carbonate vertical roller mill (VRM) operations, multiple classifier wheels operate in parallel and emit laser diffraction particle-size measurements (`d50_um`, `d97_um`) paired with mechanical process telemetry (`rotor_rpm`, `grinding_pressure_mpa`, `air_sweep_m3h`, `feed_moisture_pct`). Downstream process control relies on consistent batch summaries and D97 regression weight updates regardless of how telemetry packets arrive (single-frame streaming, micro-batches, full-window replays, shuffled network packets, multi-shard splits, or padded batches containing bypass channels).

## 2. Acyclic Module Topology

```text
classifier_intake  (causal window, mask isolation, canonical key sharding,
                    calibration-version pinning)
       |
       +----------------------------+
       v                            v
micron_span_norm            grinder_shard_fold
(midrange scaling)          (two-level compensated Decimal fold + retraction)
                                    |
                  +-----------------+-----------------+
                  v                                   v
          powder_grad_accum                   agglom_drift_fence
          (inverse-sqrt grad + fence)         (shifted softmax + quarantine)

calibration_release_gate (per-line trials, hard guardrails, RAMP/ROLLBACK verdict)

mill_state_ledger  (SQLite WAL: mill_versions, classifier_runs, retracted_channels,
                    batch_payloads, release_decisions)

powder_parity_bench (six-mode parity, fault-replay, tracemalloc benchmark)
```

Top-level `CalciteMillPipeline` coordinates write paths, propagates version fences on rollback, recomputes retained batches for reconciliation, adjudicates release decisions, and exposes deterministic JSON payloads to `http_api.py` and `cli.py`.

## 3. Numerical and Determinism Guarantees

### 3.1 Causal Intake and Mask Isolation
Frames flagged as `is_padded=True` or `is_bypass=True` are filtered before numeric parsing so filler sentinels (`NaN`, `Inf`, zeros) never alter counts, means, or variances. Timestamps strictly greater than `cutoff_ts_ms` are excluded to prevent future grind-window telemetry from leaking into historical passes. Valid frames are deduplicated and ordered by `(mill_line, wheel_ch, laser_seq)` and assigned to shards via SHA-256 of the canonical key.

### 3.2 Midrange-Anchored Scaling
Standardization anchors each feature channel at `(min_val + max_val) / 2` in 34-digit `Decimal` precision before accumulating centered residuals. Adding a large constant sensor offset shifts both the raw values and the midrange anchor identically, preserving exact residual dispersion without cancellation. Constant channels (`std_dev == 0`) and empty wheel channels return finite zero-valued z-scores and explicit diagnostic flags.

### 3.3 Two-Level Compensated Shard Fold
Level-1 shard reduction computes per-channel anchored first and second moments via compensated 34-digit `Decimal` accumulation. Level-2 merging re-anchors each shard summary onto the global midrange `(global_min + global_max) / 2` via exact parallel shift identities and merges channels in sorted key order. Published summaries are quantized to 12 decimal places, producing bit-for-bit identical digests across single-item, micro-batch, full-batch, shuffled, sharded, and padded execution. Late channel retractions drop the retracted channel's summary and re-merge remaining active channels without residual drift.

### 3.4 Micro-Batch Gradient Accumulation and Version Fencing
Per-sample D97 squared-error gradients are computed against fixed physical reference units and accumulated across micro-batches in 34-digit compensated `Decimal` arithmetic. At commit time, the average gradient is L2-clipped and applied with inverse-sqrt step decay `base_lr / sqrt(1 + step_count)`. Every stage and commit call verifies `active_version`, rejecting stale callers.

### 3.5 Agglomeration Drift Monitor and Wheel Quarantine
Per-channel agglomeration drift is evaluated against the active D97 baseline. Channels exhibiting extreme deviation relative to robust cross-channel dispersion (median and MAD) are quarantined and assigned zero weight so anomalous wheels cannot bias the plant-level weighted D97. Healthy channels are weighted using shift-stabilized exponential normalization, preventing overflow for large positive scores and avoiding zero-division underflow for large negative scores.

## 4. Transactional Persistence and Rollback Fencing

`MillStateLedgerService` configures SQLite with `PRAGMA journal_mode=WAL` and executes all state mutations inside explicit `BEGIN IMMEDIATE` transactions protected by an optimistic `expected_epoch` check:

- Replaying an existing `batch_key` with an identical canonical `payload_hash` returns `status="REPLAYED"` without mutating epoch or weights.
- Reusing an existing `batch_key` with a differing `payload_hash` raises `IdempotencyConflictError` (HTTP 409).
- Rolling back to `target_version` marks newer `mill_versions` and `classifier_runs` as `ROLLED_BACK`, increments the ledger epoch monotonically, and returns restored weights and step counts.
- `CalciteMillPipeline.rollback_version` atomically invokes `reset_for_version` on `micron_span_norm`, `rollback_to_version` (discarding pending staged micro-batches) on `powder_grad_accum`, and `reset_to_version` on `agglom_drift_fence`.

## 5. Phase-2 Evolution Hooks

1. **Multi-Quantile PSD Modeling**: Extend `MillTelemetryFrame` and `FEATURE_NAMES` to track D10, D90, and D99 laser channels while keeping the D50/D97 contract backward compatible.
2. **WAL Ledger Compaction**: Add an archival hook in `MillStateLedgerService` to compact `ROLLED_BACK` runs older than a configurable retention epoch into read-only audit snapshots.
3. **Cross-Line Distributed Shards**: Replace local in-process shard iteration in `CalciteMillPipeline` with an asynchronous worker pool consuming identical `ShardPartition` contracts over IPC.

## 6. Calibration Version Fencing and Release Adjudication

### 6.1 Why Version Pinning Is Required
When a new classifier wheel calibration runs in parallel with the legacy version, laser frames for both calibrations can be in flight simultaneously and arrive out of order. Because the fold is permutation-invariant, a frame carrying the wrong calibration version would otherwise be silently merged into the same particle size report ("串版"). Intake therefore enforces a hard one-version-per-batch rule: after the usual canonical sort and deduplication, `_enforce_version_pin` partitions frames by `calibration_version`, keeps the pinned (or deterministically lowest) version, and records every foreign-version frame as a `CALIBRATION_VERSION_MIX` rejection. No shard, fold digest, gradient, or drift summary can ever contain two versions.

### 6.2 Payload Retention and Exact Rollback Reconciliation
Every committed batch stores its canonical accepted-frame payload in `batch_payloads`. The payload is sorted by canonical key (so it is arrival-order independent) and includes the calibration version, making the payload hash version-sensitive. After an emergency rollback, `reconcile_batch` rebuilds the batch through intake, fold, and retraction on throwaway services and compares the full particle size distribution field-for-field against the stored summary. A second check replays the entire ACTIVE batch chain through a fresh gradient accumulator, proving the downstream weights and step count also return to the exact old-version checkpoint. This directly answers the requirement that re-running original powder after rollback match the old report and the downstream reconciliation.

### 6.3 System-Adjudicated Release Gate
A full-line quick cut risks the ultrafine grade, while waiting for every line to finish serially stalls the upgrade. The `CalibrationReleaseGateService` resolves the trade-off deterministically: each mill line runs an isolated candidate-vs-reference trial (`run_line_trial`, never mutating the committed ledger) that measures version-pin integrity, fold digest parity, rejection ratio, ultrafine D97 drift, P95 latency, tracemalloc peak, and 1000-sample elapsed time. The gate emits `RAMP` only when every guardrail clears on every trial; otherwise it emits `ROLLBACK` with the specific violating lines, measured values, thresholds, and rationale. The verdict and its full evidence are persisted in `release_decisions`, so the decision basis is auditable rather than implicit in an operator switch.

### 6.4 Performance Budget Preservation
The trial probe normalizes measured runtime to a 1000-sample equivalent and uses tracemalloc snapshot deltas, which stay correct even when an outer harness already traces allocations. Release guardrails are anchored to the measured old-version baseline (about 0.3 s elapsed, sub-25 ms P95, roughly 210 KiB peak for 1000 samples), so a candidate that merely matches the old version always passes while any real time or memory regression forces a rollback.
