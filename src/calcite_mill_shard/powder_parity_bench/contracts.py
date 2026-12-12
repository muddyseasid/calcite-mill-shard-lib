"""Data contracts for six-mode parity verification, fault replay, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class ModeParitySnapshot:
    """Deterministic output fingerprint captured for one execution mode."""

    mode_name: str
    active_count: int
    d50_mean: Decimal
    d97_mean: Decimal
    d97_variance: Decimal
    span_mean: Decimal
    fold_digest: str
    grad_step_digest: str


@dataclass(frozen=True)
class SixModeParityReport:
    """Comparison across single, micro, full, shuffled, sharded, and padded modes."""

    all_equal: bool
    reference_fold_digest: str
    reference_grad_digest: str
    modes: dict[str, ModeParitySnapshot]
    mismatches: tuple[str, ...]


@dataclass(frozen=True)
class FaultReplayCheck:
    """Outcome of a single fault-injection or numerical invariance check."""

    check_name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class FaultReplayReport:
    """Aggregated audit report across parity, numerical, and rollback fault checks."""

    all_passed: bool
    checks: tuple[FaultReplayCheck, ...]
    parity_report: SixModeParityReport


@dataclass(frozen=True)
class BenchProbeReport:
    """Throughput, latency, and tracemalloc memory profile for O(N) verification."""

    items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_latency_ms: float
    peak_memory_kib: float
    bytes_per_item: float
    memory_linear_ok: bool
