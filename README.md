> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Calcite Mill Shard

Pure Python 3.11 standard-library micro-batch sharding, high-precision numerical aggregation, and checkpoint ledger service for calcium carbonate vertical roller mill (VRM) ultrafine powder classification.

This service ingests multi-wheel laser diffraction telemetry (rotor RPM, grinding pressure, air-sweep flow, feed moisture, D50 and D97 particle sizes), computes shift-invariant feature scaling and two-level compensated reductions across deterministic shards, accumulates D97 regression gradients with version fencing, monitors cross-batch agglomeration drift, and persists state transitions in a local SQLite WAL ledger.

## Local Python Quickstart

No third-party dependencies or virtual environment setup are required; Python 3.11+ standard library is sufficient.

Run the full unit test suite (executes in under 1 second):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is installed in your local environment, it discovers the same `unittest` test cases:

```bash
PYTHONPATH=src pytest -q
```

Run the built-in CLI workflows:

```bash
# End-to-end demonstration: batch commit, idempotent replay, retraction, rollback, parity
PYTHONPATH=src python3 -m calcite_mill_shard demo

# Six-mode equivalence, large-offset invariance, quarantine, and rollback fault replay
PYTHONPATH=src python3 -m calcite_mill_shard fault-replay

# Recompute a retained batch post-rollback and reconcile it against the old-version ledger
PYTHONPATH=src python3 -m calcite_mill_shard reconcile --db ./mill.sqlite3 --batch-key orig-batch-1

# System-adjudicated ramp/rollback over per-line trials (clean + injected-failure scenarios)
PYTHONPATH=src python3 -m calcite_mill_shard release-gate --scenario clean

# Throughput, P95 latency, and tracemalloc memory linearity benchmark
PYTHONPATH=src python3 -m calcite_mill_shard bench --items 360 --batches 18

# Start the pure-stdlib HTTP API server locally
PYTHONPATH=src python3 -m calcite_mill_shard serve --host 127.0.0.1 --port 8000
```

## Architecture and Modules

The package under `src/calcite_mill_shard/` is organized into eight physically isolated subpackages arranged in a strict acyclic dependency graph:

| Subpackage | Responsibility |
| --- | --- |
| `classifier_intake` | Validates vertical roller mill telemetry, enforces causal grind-window cutoffs, isolates bypass/padded sentinels, rejects non-finite inputs, and assigns deterministic `(mill_line, wheel_ch, laser_seq)` shards. |
| `micron_span_norm` | Computes midrange-anchored scaling for D50/D97 span and mill process variables, guarding against large-offset precision loss, zero-variance channels, and empty wheel channels. |
| `grinder_shard_fold` | Performs two-level canonical sorted-key compensated `Decimal(prec=34)` reductions that yield identical digests across single-item, micro-batch, full-batch, shuffled, sharded, and padded execution, plus late channel retraction. |
| `powder_grad_accum` | Accumulates micro-batch D97 prediction gradients with inverse-sqrt step decay, L2 norm clipping, strict version fencing, and atomic staged-buffer discard on rollback. |
| `agglom_drift_fence` | Tracks cross-batch powder agglomeration drift, computes shift-stabilized channel probability weights, quarantines anomalous outlier wheels, and enforces classifier-version fencing. |
| `calibration_release_gate` | Adjudicates per-line calibration trials against hard guardrails (version pin, digest parity, reject ratio, ultrafine D97 drift, latency, memory, 1000-sample elapsed time) and emits a system-decided RAMP/ROLLBACK verdict with persisted evidence. |
| `mill_state_ledger` | Persists `mill_versions`, `classifier_runs`, `retracted_channels`, retained `batch_payloads`, and `release_decisions` in SQLite WAL using `BEGIN IMMEDIATE`, optimistic epoch checks, idempotent batch replay/conflict detection, in-place schema migration, and atomic rollback. |
| `powder_parity_bench` | Provides the six-mode equivalence harness, fault-replay verification suite, and `tracemalloc` benchmark probe. |

Top-level orchestration lives in `pipeline.py`, HTTP routing in `http_api.py`, and CLI parsing in `cli.py`. Detailed design notes and interface specifications are available in `docs/DESIGN.md` and `docs/SPEC.md`.

## HTTP API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/healthz` | Liveness status, active version, current epoch, and SQLite journal mode. |
| `GET` | `/routes` | JSON index of registered API endpoints. |
| `POST` | `/api/v1/mill/batches` | Submit a classifier telemetry batch (`batch_key`, `frames`, `cutoff_ts_ms`, optional `expected_epoch`, `retracted_channels`). |
| `GET` | `/api/v1/mill/ledger` | Inspect active checkpoint weights, module fence versions, runs, and retractions. |
| `POST` | `/api/v1/mill/rollback` | Roll back the ledger to `target_version` and atomically reset scaling, gradient, and drift modules. |
| `POST` | `/api/v1/mill/retractions` | Record a late wheel-channel retraction and recompute active fold statistics. |
| `POST` | `/api/v1/mill/parity` | Trigger a six-mode equivalence verification over deterministic synthetic telemetry. |
| `POST` | `/api/v1/mill/reconcile` | Recompute a retained batch after rollback and verify old-version distribution and downstream checkpoint parity. |
| `POST` | `/api/v1/mill/release-gate` | Submit per-line trial evidence and receive a system-adjudicated RAMP/ROLLBACK decision with the recorded basis. |

## Calibration Version Safety

Batches carry an optional `calibration_version` (default `legacy-v1`). When old and new classifier calibrations accept orders in parallel through the same mill commit/rollback ports, intake enforces a strict **one version per batch** rule: out-of-order laser frames from a foreign calibration version are quarantined with a `calibration_version_mix` rejection instead of being folded into the report, so a batch's particle size distribution can never blend versions ("串版"). The accepted version is stamped on every ledger run and included in the idempotency payload hash.

After an emergency rollback, `reconcile` recomputes an original-powder batch from its retained canonical payload and proves that the particle size distribution (`fold_digest`, D50/D97 mean, variance, span) and the replayed downstream gradient chain match the old-version ledger exactly. The release gate then decides whether the new calibration may ramp line-by-line or must be rolled back, persisting every verdict and its guardrail evidence in the ledger.

## Configuration and Phase-2 Roadmap

Runtime defaults are stored in `config/defaults.json`, including `shard_count`, `base_learning_rate`, `gradient_clip_norm`, `softmax_temperature`, `agglom_quarantine_z`, `drift_alert_threshold`, `default_calibration_version`, and the `release_gate` guardrail thresholds.

Planned Phase-2 extensions documented in `docs/DESIGN.md`:

1. Multi-quantile particle size distribution fitting (D10/D50/D90/D97/D99) alongside the current D50/D97 span vector.
2. Periodic SQLite WAL checkpoint compaction and cold archival of rolled-back `classifier_runs`.
3. Cross-plant asynchronous shard fan-out for multi-line calcium carbonate production lines sharing a common D97 controller.

## Optional Container Deployment

To build and launch the HTTP service in a container mapped to host port `18578`:

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18578/healthz
```

Stop and remove the container when finished:

```bash
docker compose down
```
