# Technical Specification: Calcite Mill Shard

## 1. Input Telemetry Schema

Each telemetry frame submitted to `ClassifierIntakeService` or `POST /api/v1/mill/batches` carries the following fields:

| Field | Type | Constraints |
| --- | --- | --- |
| `mill_line` | `str` | Non-empty vertical roller mill identifier (e.g., `VRM-A`). |
| `wheel_ch` | `str` | Non-empty classifier wheel channel identifier (e.g., `W1`..`W4`). |
| `laser_seq` | `int` | Non-negative laser diffraction sequence counter. |
| `event_ts_ms` | `int` | Event timestamp in epoch milliseconds; must satisfy `window_start_ts_ms <= event_ts_ms <= cutoff_ts_ms`. |
| `rotor_rpm` | `Decimal` | Finite, `>= 0` (upper bound configurable via `IntakeWindowPolicy`). |
| `grinding_pressure_mpa` | `Decimal` | Finite, `>= 0`. |
| `air_sweep_m3h` | `Decimal` | Finite, `>= 0`. |
| `feed_moisture_pct` | `Decimal` | Finite, `>= 0`. |
| `d50_um` | `Decimal` | Finite, strictly `> 0`. |
| `d97_um` | `Decimal` | Finite, `>= d50_um`. |
| `is_bypass` | `bool` | Optional (default `false`); when `true`, frame is masked prior to numeric reduction. |
| `is_padded` | `bool` | Optional (default `false`); when `true`, sentinel frame is masked prior to numeric reduction. |
| `calibration_version` | `str` | Optional (default `legacy-v1`); non-empty classifier calibration version tag. Every frame accepted into one batch MUST share the same version. |

### 1.1 Calibration Version Pinning

1. A batch submitted with `expected_calibration_version` (or the pipeline default) accepts only frames carrying that version; frames from any other version are quarantined with reason `calibration_version_mix` and never reach the shard fold, so one batch can never blend old- and new-version particle size reports.
2. When no version is pinned, the surviving batch version is chosen deterministically as the lexicographically lowest present version, independent of arrival order.
3. Malformed tags (empty, non-string, embedded whitespace) are rejected with `malformed_calibration_version`.
4. The accepted version is recorded on `classifier_runs.calibration_version`, included in the canonical payload hash, and exposed in every batch summary as `version_pin_held` / `version_mix_count`.

## 2. Numerical Invariants

1. **Six-Mode Equivalence**: For any valid frame set `S`, executing `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded` modes MUST yield identical `fold_digest`, `d50_mean`, `d97_mean`, `d97_variance`, `span_mean`, and `grad_step_digest`.
2. **Shift Invariance**: Adding a constant offset up to `10^12` to `d50_um` and `d97_um` MUST preserve exact `variance`, `std_dev`, `span_um` mean, and standardized z-scores.
3. **Channel Edge Guards**: Constant-valued channels MUST yield `std_dev == 0`, `constant_channel == True`, and finite zero z-scores. Empty channels MUST yield `sample_count == 0` and `empty_channel == True`.
4. **Channel Weight Stability**: Shifted channel weighting MUST return finite non-negative weights summing to `1.0` (within `1e-6`) for extreme logit ranges such as `[+5000, +4999]` and `[-5000, -5001]`.
5. **Retraction Exactness**: Retracting wheel channel `C` from a folded batch MUST yield the exact same `fold_digest` as folding the input batch with channel `C` omitted from the start.

## 3. SQLite WAL Ledger Contracts

Database tables created in `MillStateLedgerService`:

- `ledger_meta(id, active_version, current_epoch)`
- `mill_versions(version_id, parent_version, epoch, batch_key, payload_hash, weights_json, step_count, norm_anchors_json, status, created_at_ms)`
- `classifier_runs(batch_key, version_id, epoch, payload_hash, record_count, summary_json, status, created_at_ms, calibration_version)`
- `retracted_channels(retraction_id, wheel_ch, batch_key, reason, applied_version, created_at_ms)`
- `batch_payloads(batch_key, calibration_version, cutoff_ts_ms, retracted_channels_json, canonical_payload_json, created_at_ms)` retains the canonical accepted-frame snapshot so any batch can be recomputed after rollback.
- `release_decisions(decision_id, decided_at_ms, decision, scope, trial_count, lines_json, guardrails_json, evidence_json, rationale)` records every system-adjudicated RAMP/ROLLBACK verdict with its evidence basis.

Pre-existing ledger files opened by the new service are migrated in place: the `calibration_version` column is added with default `legacy-v1`, and the two new tables are created without touching historical rows.

### 3.1 Rollback Reconciliation Contract

After an emergency rollback, `POST /api/v1/mill/reconcile` (or `CalciteMillPipeline.reconcile_batch`) recomputes a retained batch on isolated services without mutating live state and verifies:

1. **Particle size distribution parity**: recomputed `fold_digest`, `d50_mean`, `d97_mean`, `d97_variance`, and `span_mean` equal the stored old-version summary field-for-field.
2. **Downstream checkpoint parity**: replaying every still-ACTIVE batch through a fresh gradient accumulator reproduces the head weights, step count, and per-batch `grad_step_digest`.

The verdict reports `reconciled = distribution_match AND downstream_chain_match`.

### 3.2 Release Gate Guardrails

The release gate evaluates one `LineTrialReport` per mill line and returns `RAMP` only when every trial clears all guardrails; any violation yields `ROLLBACK`:

| Guardrail | Threshold (default) | Meaning |
| --- | --- | --- |
| `version_pin` | must hold | no mixed calibration versions inside a batch |
| `fold_digest_parity` | exact match | candidate distribution equals old-version reference |
| `reject_ratio` | `<= 0.02` | intake rejection rate |
| `ultrafine_d97_drift` | `<= 0.05` | relative D97 drift for the ultrafine grade wheel |
| `p95_latency` | `<= 25 ms` | per-batch P95 latency (old-version upper bound) |
| `peak_memory` | `<= 32768 KiB` | tracemalloc peak (old-version upper bound) |
| `thousand_sample_elapsed` | `<= 1500 ms` | 1000-sample-equivalent sampling elapsed time |
| `line_coverage` | `>= 1` line | minimum number of completed line trials |

Error mapping in HTTP API:
- `400 Bad Request`: malformed JSON, missing required fields, or invalid types.
- `404 Not Found`: unknown route, inactive/missing `target_version` on rollback, or unknown `batch_key` on reconciliation.
- `409 Conflict`: `IdempotencyConflictError` (reused `batch_key` with mismatched payload hash) or `LedgerConcurrencyError` (stale `expected_epoch`).

## 4. CLI Contract

```text
python3 -m calcite_mill_shard demo [--db PATH]
python3 -m calcite_mill_shard bench [--items N] [--batches B] [--shards S]
python3 -m calcite_mill_shard fault-replay [--db PATH]
python3 -m calcite_mill_shard reconcile --db PATH --batch-key KEY
python3 -m calcite_mill_shard release-gate [--db PATH] [--scenario clean|ultrafine_drift|version_mix|slow_path]
python3 -m calcite_mill_shard serve [--host HOST] [--port PORT] [--db PATH] [--config FILE]
```

All non-server subcommands write structured JSON to stdout and return exit code `0` on pass or non-zero on verification failure. The `release-gate` subcommand exits `0` for RAMP and `1` for ROLLBACK.

## 5. Performance and Memory Bounds

- Full unit test execution time MUST remain under `1.0s` on local Python 3.11.
- Benchmark runs (`bench`) track per-batch P95 latency and `tracemalloc` peak memory, enforcing linear memory growth without retaining unreferenced raw batch payloads across committed epochs.
