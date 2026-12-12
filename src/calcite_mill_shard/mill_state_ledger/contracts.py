"""Data contracts for SQLite WAL mill version and classifier run ledger."""

from __future__ import annotations

from dataclasses import dataclass


class LedgerConcurrencyError(RuntimeError):
    """Raised when optimistic epoch check fails under concurrent writes."""


class IdempotencyConflictError(RuntimeError):
    """Raised when an existing batch_key is reused with a different payload hash."""


class VersionNotFoundError(LookupError):
    """Raised when a requested rollback version does not exist or is inactive."""


@dataclass(frozen=True)
class MillVersionRecord:
    """Versioned checkpoint of D97 model weights and scaling anchors."""

    version_id: int
    parent_version: int
    epoch: int
    batch_key: str
    payload_hash: str
    weights_json: str
    step_count: int
    norm_anchors_json: str
    status: str
    created_at_ms: int


@dataclass(frozen=True)
class ClassifierRunRecord:
    """Audit record for a single committed classifier micro-batch run."""

    batch_key: str
    version_id: int
    epoch: int
    payload_hash: str
    record_count: int
    summary_json: str
    status: str
    created_at_ms: int
    calibration_version: str = "legacy-v1"


@dataclass(frozen=True)
class BatchPayloadRecord:
    """Canonical accepted-frame snapshot retained for rollback recompute and reconciliation."""

    batch_key: str
    calibration_version: str
    cutoff_ts_ms: int
    retracted_channels_json: str
    canonical_payload_json: str
    created_at_ms: int


@dataclass(frozen=True)
class ReleaseDecisionRecord:
    """System-adjudicated ramp/rollback decision with the evidence that justified it."""

    decision_id: int
    decided_at_ms: int
    decision: str
    scope: str
    trial_count: int
    lines_json: str
    guardrails_json: str
    evidence_json: str
    rationale: str


@dataclass(frozen=True)
class RetractedChannelRecord:
    """Late-arriving channel retraction persisted in the ledger."""

    retraction_id: int
    wheel_ch: str
    batch_key: str
    reason: str
    applied_version: int
    created_at_ms: int


@dataclass(frozen=True)
class CommitBatchOutcome:
    """Outcome of a transactional batch commit or idempotent replay."""

    version_id: int
    epoch: int
    batch_key: str
    replayed: bool
    status: str


@dataclass(frozen=True)
class RollbackOutcome:
    """Atomic rollback result carrying restored state for downstream fencing."""

    target_version: int
    previous_version: int
    new_epoch: int
    rolled_back_versions: tuple[int, ...]
    restored_weights_json: str
    restored_step_count: int
    restored_anchors_json: str


@dataclass(frozen=True)
class LedgerSnapshot:
    """Observable snapshot of active version, epoch, runs, and retractions."""

    active_version: int
    current_epoch: int
    journal_mode: str
    versions: tuple[MillVersionRecord, ...]
    runs: tuple[ClassifierRunRecord, ...]
    retractions: tuple[RetractedChannelRecord, ...]
    payloads: tuple[BatchPayloadRecord, ...] = ()
    release_decisions: tuple[ReleaseDecisionRecord, ...] = ()
