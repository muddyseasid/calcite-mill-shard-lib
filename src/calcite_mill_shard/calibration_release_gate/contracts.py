"""Data contracts for the classifier calibration release gate adjudicator."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal


@dataclass(frozen=True)
class ReleaseGuardrails:
    """Hard guardrails that decide whether a calibration version may ramp.

    All thresholds default to the baseline (old-version) upper bounds so a
    trial that merely matches the old version never trips the gate.
    """

    max_p95_batch_latency_ms: float = 25.0
    max_peak_memory_kib: float = 32_768.0
    max_1000_sample_elapsed_ms: float = 1_500.0
    max_reject_ratio: Decimal = Decimal("0.02")
    max_ultrafine_d97_drift_ratio: Decimal = Decimal("0.05")
    min_lines_evaluated: int = 1
    require_version_pin_held: bool = True


@dataclass(frozen=True)
class LineTrialReport:
    """Trial outcome for one mill line running a candidate calibration version."""

    mill_line: str
    calibration_version: str
    sample_count: int
    accepted_count: int
    rejected_count: int
    version_pin_held: bool
    fold_digest: str
    reference_fold_digest: str
    digest_matches: bool
    ultrafine_d97_um: Decimal
    reference_ultrafine_d97_um: Decimal
    ultrafine_d97_drift_ratio: Decimal
    p95_batch_latency_ms: float
    peak_memory_kib: float
    elapsed_ms_1000: float

    @property
    def reject_ratio(self) -> Decimal:
        total = self.accepted_count + self.rejected_count
        if total == 0:
            return Decimal("0")
        return (Decimal(self.rejected_count) / Decimal(total)).quantize(Decimal("0.000001"))


@dataclass(frozen=True)
class GuardrailViolation:
    """Single failed guardrail with the measured value that crossed it."""

    guardrail: str
    mill_line: str
    measured: str
    threshold: str
    detail: str


@dataclass(frozen=True)
class ReleaseGateDecision:
    """Deterministic ramp/rollback adjudication and the full evidence behind it."""

    decision: str
    scope: str
    candidate_version: str
    trial_count: int
    lines: tuple[str, ...]
    violations: tuple[GuardrailViolation, ...]
    guardrails: ReleaseGuardrails
    evidence: dict[str, object] = field(default_factory=dict)

    @property
    def allowed_to_ramp(self) -> bool:
        return self.decision == "RAMP"

    def rationale_lines(self) -> list[str]:
        """Human-readable justification suitable for ledger audit."""
        if self.allowed_to_ramp:
            return [
                f"all {self.trial_count} line trial(s) cleared {len(self.guardrail_names())} guardrails",
                f"candidate={self.candidate_version} scope={self.scope}",
            ]
        return [
            f"{v.guardrail} failed on {v.mill_line}: measured={v.measured} threshold={v.threshold} ({v.detail})"
            for v in self.violations
        ]

    def guardrail_names(self) -> tuple[str, ...]:
        return (
            "version_pin",
            "fold_digest_parity",
            "reject_ratio",
            "ultrafine_d97_drift",
            "p95_latency",
            "peak_memory",
            "thousand_sample_elapsed",
            "line_coverage",
        )
