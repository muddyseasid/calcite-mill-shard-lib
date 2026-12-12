"""Pure-stdlib ThreadingHTTPServer API and direct-dispatch router."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from calcite_mill_shard.mill_state_ledger import (
    IdempotencyConflictError,
    LedgerConcurrencyError,
    VersionNotFoundError,
)
from calcite_mill_shard.pipeline import CalciteMillPipeline

API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and ledger epoch"},
    {"method": "GET", "path": "/routes", "description": "Registered HTTP API routes"},
    {"method": "POST", "path": "/api/v1/mill/batches", "description": "Ingest and fold classifier micro-batch"},
    {"method": "GET", "path": "/api/v1/mill/ledger", "description": "Inspect SQLite WAL ledger and fence state"},
    {"method": "POST", "path": "/api/v1/mill/rollback", "description": "Roll back version and fence modules"},
    {"method": "POST", "path": "/api/v1/mill/retractions", "description": "Record late wheel channel retraction"},
    {"method": "POST", "path": "/api/v1/mill/parity", "description": "Run six-mode equivalence audit"},
    {"method": "POST", "path": "/api/v1/mill/reconcile", "description": "Recompute a batch post-rollback and reconcile against old-version ledger"},
    {"method": "POST", "path": "/api/v1/mill/release-gate", "description": "Adjudicate ramp versus rollback from per-line trial evidence"},
)


class MillApiRouter:
    """Socket-free request dispatcher backed by CalciteMillPipeline."""

    def __init__(self, pipeline: CalciteMillPipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Route HTTP method and path to domain operations and return (status, json_body)."""
        path = urlparse(raw_path).path.rstrip("/") or "/"
        verb = method.upper()

        if verb == "GET" and path == "/healthz":
            state = self._pipeline.get_ledger_state()
            return int(HTTPStatus.OK), {
                "status": "ok",
                "service": "calcite_mill_shard",
                "active_version": state["active_version"],
                "current_epoch": state["current_epoch"],
                "journal_mode": state["journal_mode"],
            }

        if verb == "GET" and path == "/routes":
            return int(HTTPStatus.OK), {"routes": list(API_ROUTES)}

        if verb == "GET" and path == "/api/v1/mill/ledger":
            return int(HTTPStatus.OK), self._pipeline.get_ledger_state()

        if verb == "POST":
            payload, err = self._parse_json_body(body_bytes)
            if err is not None:
                return int(HTTPStatus.BAD_REQUEST), {"error": err}
            return self._dispatch_post(path, payload)

        return int(HTTPStatus.NOT_FOUND), {"error": f"route not found: {verb} {path}"}

    def _dispatch_post(
        self, path: str, payload: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        try:
            if path == "/api/v1/mill/batches":
                batch_key = str(payload.get("batch_key", "")).strip()
                frames = payload.get("frames")
                if not batch_key or not isinstance(frames, list):
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "batch_key (str) and frames (list) are required"
                    }
                cutoff_ts_ms = int(payload.get("cutoff_ts_ms", 2_000_000_000_000))
                expected_epoch = payload.get("expected_epoch")
                if expected_epoch is not None:
                    expected_epoch = int(expected_epoch)
                retracted = payload.get("retracted_channels", [])
                calibration_version = payload.get("calibration_version")
                if calibration_version is not None:
                    calibration_version = str(calibration_version).strip()
                res = self._pipeline.submit_batch(
                    batch_key=batch_key,
                    raw_frames=frames,
                    cutoff_ts_ms=cutoff_ts_ms,
                    expected_epoch=expected_epoch,
                    retracted_channels=list(retracted) if isinstance(retracted, list) else [],
                    calibration_version=calibration_version,
                )
                return int(HTTPStatus.OK), res

            if path == "/api/v1/mill/rollback":
                if "target_version" not in payload:
                    return int(HTTPStatus.BAD_REQUEST), {"error": "target_version is required"}
                target_version = int(payload["target_version"])
                expected_epoch = payload.get("expected_epoch")
                if expected_epoch is not None:
                    expected_epoch = int(expected_epoch)
                res = self._pipeline.rollback_version(
                    target_version=target_version,
                    expected_epoch=expected_epoch,
                )
                return int(HTTPStatus.OK), res

            if path == "/api/v1/mill/retractions":
                wheel_ch = str(payload.get("wheel_ch", "")).strip()
                batch_key = str(payload.get("batch_key", "")).strip()
                reason = str(payload.get("reason", "late_sensor_fault"))
                if not wheel_ch or not batch_key:
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "wheel_ch and batch_key are required"
                    }
                expected_epoch = payload.get("expected_epoch")
                if expected_epoch is not None:
                    expected_epoch = int(expected_epoch)
                res = self._pipeline.retract_channel(
                    wheel_ch=wheel_ch,
                    batch_key=batch_key,
                    reason=reason,
                    expected_epoch=expected_epoch,
                )
                return int(HTTPStatus.OK), res

            if path == "/api/v1/mill/parity":
                sample_count = int(payload.get("sample_count", 24))
                seed = int(payload.get("seed", 1509))
                res = self._pipeline.run_parity_audit(sample_count=sample_count, seed=seed)
                return int(HTTPStatus.OK), res

            if path == "/api/v1/mill/reconcile":
                batch_key = str(payload.get("batch_key", "")).strip()
                if not batch_key:
                    return int(HTTPStatus.BAD_REQUEST), {"error": "batch_key is required"}
                res = self._pipeline.reconcile_batch(batch_key=batch_key)
                return int(HTTPStatus.OK), res

            if path == "/api/v1/mill/release-gate":
                res = self._dispatch_release_gate(payload)
                if isinstance(res, tuple):
                    return res
                return int(HTTPStatus.OK), res

            return int(HTTPStatus.NOT_FOUND), {"error": f"route not found: POST {path}"}
        except (IdempotencyConflictError, LedgerConcurrencyError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc)}
        except VersionNotFoundError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": str(exc)}
        except KeyError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": str(exc)}
        except (ValueError, TypeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc)}

    def _dispatch_release_gate(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]] | dict[str, Any]:
        from calcite_mill_shard.calibration_release_gate import LineTrialReport
        from decimal import Decimal

        raw_trials = payload.get("trials")
        if not isinstance(raw_trials, list) or not raw_trials:
            return int(HTTPStatus.BAD_REQUEST), {"error": "trials (non-empty list) is required"}
        try:
            trials = [
                LineTrialReport(
                    mill_line=str(item["mill_line"]),
                    calibration_version=str(item["calibration_version"]),
                    sample_count=int(item["sample_count"]),
                    accepted_count=int(item["accepted_count"]),
                    rejected_count=int(item["rejected_count"]),
                    version_pin_held=bool(item["version_pin_held"]),
                    fold_digest=str(item["fold_digest"]),
                    reference_fold_digest=str(item["reference_fold_digest"]),
                    digest_matches=bool(item["digest_matches"]),
                    ultrafine_d97_um=Decimal(str(item["ultrafine_d97_um"])),
                    reference_ultrafine_d97_um=Decimal(str(item["reference_ultrafine_d97_um"])),
                    ultrafine_d97_drift_ratio=Decimal(str(item["ultrafine_d97_drift_ratio"])),
                    p95_batch_latency_ms=float(item["p95_batch_latency_ms"]),
                    peak_memory_kib=float(item["peak_memory_kib"]),
                    elapsed_ms_1000=float(item["elapsed_ms_1000"]),
                )
                for item in raw_trials
            ]
        except (KeyError, TypeError, ValueError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": f"invalid trial entry: {exc}"}
        scope = str(payload.get("scope", "all_lines"))
        persist = bool(payload.get("persist", True))
        return self._pipeline.adjudicate_release(trials, scope=scope, persist=persist)

    @staticmethod
    def _parse_json_body(body_bytes: bytes) -> tuple[dict[str, Any], str | None]:
        if not body_bytes:
            return {}, None
        try:
            decoded = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return {}, f"invalid JSON payload: {exc}"
        if not isinstance(decoded, dict):
            return {}, "JSON root must be an object"
        return decoded, None


def create_http_server(
    pipeline: CalciteMillPipeline,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given host and port."""
    router = MillApiRouter(pipeline)

    class MillRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            status, payload = router.dispatch("GET", self.path)
            self._send_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            status, payload = router.dispatch("POST", self.path, raw)
            self._send_json(status, payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return ThreadingHTTPServer((host, port), MillRequestHandler)
