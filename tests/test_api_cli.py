"""Tests for HTTP API direct dispatch, ephemeral-port smoke, and CLI commands."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request

from calcite_mill_shard.cli import run_cli
from calcite_mill_shard.http_api import MillApiRouter, create_http_server
from calcite_mill_shard.pipeline import CalciteMillPipeline, PipelineConfig


def _api_frames(start_seq: int = 1, count: int = 4) -> list[dict[str, object]]:
    return [
        {
            "mill_line": "VRM-A",
            "wheel_ch": f"W{(i % 4) + 1}",
            "laser_seq": start_seq + i,
            "event_ts_ms": 10_000 + i * 100,
            "rotor_rpm": 340.0 + i,
            "grinding_pressure_mpa": 2.0,
            "air_sweep_m3h": 24500.0,
            "feed_moisture_pct": 0.9,
            "d50_um": 2.4,
            "d97_um": 9.9 + i * 0.1,
        }
        for i in range(count)
    ]


class TestApiAndCli(unittest.TestCase):
    """Covers socket-free HTTP routing, ephemeral server smoke, and CLI subcommands."""

    def setUp(self) -> None:
        self.pipeline = CalciteMillPipeline(PipelineConfig(db_path=":memory:"))
        self.router = MillApiRouter(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_dispatch(self) -> None:
        st_h, body_h = self.router.dispatch("GET", "/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["active_version"], 0)

        st_r, body_r = self.router.dispatch("GET", "/routes")
        self.assertEqual(st_r, 200)
        paths = {r["path"] for r in body_r["routes"]}
        self.assertIn("/api/v1/mill/batches", paths)
        self.assertIn("/api/v1/mill/rollback", paths)

    def test_batch_commit_replay_conflict_and_rollback_via_router(self) -> None:
        req1 = json.dumps(
            {"batch_key": "api-b1", "frames": _api_frames(1, 4), "cutoff_ts_ms": 50_000}
        ).encode("utf-8")
        st1, b1 = self.router.dispatch("POST", "/api/v1/mill/batches", req1)
        self.assertEqual(st1, 200)
        self.assertEqual(b1["version_id"], 1)

        # Idempotent replay
        st_rep, b_rep = self.router.dispatch("POST", "/api/v1/mill/batches", req1)
        self.assertEqual(st_rep, 200)
        self.assertTrue(b_rep["replayed"])

        # Conflict on same batch_key with modified payload
        req_conflict = json.dumps(
            {"batch_key": "api-b1", "frames": _api_frames(50, 4), "cutoff_ts_ms": 50_000}
        ).encode("utf-8")
        st_c, _ = self.router.dispatch("POST", "/api/v1/mill/batches", req_conflict)
        self.assertEqual(st_c, 409)

        # Second batch + rollback to v1
        req2 = json.dumps(
            {"batch_key": "api-b2", "frames": _api_frames(10, 4), "cutoff_ts_ms": 50_000}
        ).encode("utf-8")
        st2, b2 = self.router.dispatch("POST", "/api/v1/mill/batches", req2)
        self.assertEqual(st2, 200)
        self.assertEqual(b2["version_id"], 2)

        rb_req = json.dumps({"target_version": 1}).encode("utf-8")
        st_rb, rb = self.router.dispatch("POST", "/api/v1/mill/rollback", rb_req)
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb["target_version"], 1)
        self.assertEqual(rb["module_versions"], {"norm": 1, "grad": 1, "drift": 1})

        st_l, ledger = self.router.dispatch("GET", "/api/v1/mill/ledger")
        self.assertEqual(st_l, 200)
        self.assertEqual(ledger["active_version"], 1)

    def test_retraction_and_parity_endpoints(self) -> None:
        req1 = json.dumps(
            {"batch_key": "ret-b1", "frames": _api_frames(1, 4), "cutoff_ts_ms": 50_000}
        ).encode("utf-8")
        self.router.dispatch("POST", "/api/v1/mill/batches", req1)

        ret_req = json.dumps(
            {"wheel_ch": "W2", "batch_key": "ret-b1", "reason": "seal_drift"}
        ).encode("utf-8")
        st_ret, body_ret = self.router.dispatch("POST", "/api/v1/mill/retractions", ret_req)
        self.assertEqual(st_ret, 200)
        self.assertEqual(body_ret["wheel_ch"], "W2")

        st_p, body_p = self.router.dispatch(
            "POST", "/api/v1/mill/parity", json.dumps({"sample_count": 12}).encode("utf-8")
        )
        self.assertEqual(st_p, 200)
        self.assertTrue(body_p["all_equal"])

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_http_server(self.pipeline, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        code = run_cli(["demo", "--db", ":memory:"], out=buf)
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["parity_all_equal"])
        self.assertTrue(data["batch_1_replay"]["replayed"])

    def test_cli_bench_outputs_linear_memory_report(self) -> None:
        buf = io.StringIO()
        code = run_cli(["bench", "--items", "60", "--batches", "6"], out=buf)
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["items"], 60)
        self.assertTrue(data["memory_linear_ok"])

    def test_cli_fault_replay_passes_all_checks(self) -> None:
        buf = io.StringIO()
        code = run_cli(["fault-replay", "--db", ":memory:"], out=buf)
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["all_passed"])
        self.assertEqual(len(data["checks"]), 6)

    def test_batch_version_pin_and_reconcile_endpoints(self) -> None:
        frames = _api_frames(1, 6)
        for frame in frames:
            frame["calibration_version"] = "calib-v2"
        req = json.dumps(
            {
                "batch_key": "pin-b1",
                "frames": frames,
                "cutoff_ts_ms": 50_000,
                "calibration_version": "calib-v2",
            }
        ).encode("utf-8")
        st, body = self.router.dispatch("POST", "/api/v1/mill/batches", req)
        self.assertEqual(st, 200)
        self.assertEqual(body["calibration_version"], "calib-v2")
        self.assertTrue(body["version_pin_held"])

        st_rec, rec = self.router.dispatch(
            "POST",
            "/api/v1/mill/reconcile",
            json.dumps({"batch_key": "pin-b1"}).encode("utf-8"),
        )
        self.assertEqual(st_rec, 200)
        self.assertTrue(rec["reconciled"])
        self.assertTrue(rec["distribution_match"])
        self.assertTrue(rec["downstream_chain_match"])

    def test_reconcile_unknown_batch_returns_404(self) -> None:
        st, body = self.router.dispatch(
            "POST",
            "/api/v1/mill/reconcile",
            json.dumps({"batch_key": "missing"}).encode("utf-8"),
        )
        self.assertEqual(st, 404)
        self.assertIn("error", body)

    def test_release_gate_endpoint_rolls_back_on_violation(self) -> None:
        trial = {
            "mill_line": "VRM-A",
            "calibration_version": "calib-v2",
            "sample_count": 100,
            "accepted_count": 99,
            "rejected_count": 1,
            "version_pin_held": False,
            "fold_digest": "d1",
            "reference_fold_digest": "d0",
            "digest_matches": False,
            "ultrafine_d97_um": "12.0",
            "reference_ultrafine_d97_um": "10.0",
            "ultrafine_d97_drift_ratio": "0.20",
            "p95_batch_latency_ms": 12.0,
            "peak_memory_kib": 200.0,
            "elapsed_ms_1000": 400.0,
        }
        st, body = self.router.dispatch(
            "POST",
            "/api/v1/mill/release-gate",
            json.dumps({"trials": [trial], "scope": "VRM-A"}).encode("utf-8"),
        )
        self.assertEqual(st, 200)
        self.assertEqual(body["decision"], "ROLLBACK")
        self.assertFalse(body["allowed_to_ramp"])
        guardrails = {v["guardrail"] for v in body["violations"]}
        self.assertIn("version_pin", guardrails)
        self.assertIn("fold_digest_parity", guardrails)
        self.assertIn("ultrafine_d97_drift", guardrails)

    def test_release_gate_endpoint_rejects_malformed_trial(self) -> None:
        st, body = self.router.dispatch(
            "POST",
            "/api/v1/mill/release-gate",
            json.dumps({"trials": [{"mill_line": "VRM-A"}]}).encode("utf-8"),
        )
        self.assertEqual(st, 400)

    def test_new_routes_are_registered(self) -> None:
        st, body = self.router.dispatch("GET", "/routes")
        self.assertEqual(st, 200)
        paths = {r["path"] for r in body["routes"]}
        self.assertIn("/api/v1/mill/reconcile", paths)
        self.assertIn("/api/v1/mill/release-gate", paths)


if __name__ == "__main__":
    unittest.main()
