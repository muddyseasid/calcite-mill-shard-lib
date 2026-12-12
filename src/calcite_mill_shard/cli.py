"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
from pathlib import Path
import sys
from typing import TextIO

from calcite_mill_shard.http_api import create_http_server
from calcite_mill_shard.pipeline import CalciteMillPipeline, PipelineConfig
from calcite_mill_shard.powder_parity_bench import PowderParityBenchService


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser with demo, bench, fault-replay, and serve subcommands."""
    parser = argparse.ArgumentParser(
        prog="calcite_mill_shard",
        description="Calcium carbonate vertical roller mill micro-batch shard pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_demo = subparsers.add_parser("demo", help="Run end-to-end mill aggregation demo")
    p_demo.add_argument("--db", default=":memory:", help="SQLite ledger path")

    p_bench = subparsers.add_parser("bench", help="Run O(N) throughput and memory benchmark")
    p_bench.add_argument("--items", type=int, default=240, help="Total telemetry frames")
    p_bench.add_argument("--batches", type=int, default=12, help="Micro-batch count")
    p_bench.add_argument("--shards", type=int, default=4, help="Deterministic shard count")

    p_fault = subparsers.add_parser(
        "fault-replay", help="Run six-mode parity, retraction, and rollback fault replay"
    )
    p_fault.add_argument("--db", default=":memory:", help="SQLite ledger path")

    p_serve = subparsers.add_parser("serve", help="Start pure-stdlib HTTP API server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.add_argument(
        "--db",
        default=os.environ.get("CALCITE_MILL_DB", ":memory:"),
        help="SQLite WAL ledger path",
    )
    p_serve.add_argument(
        "--config",
        default="",
        help="Optional path to defaults.json configuration file",
    )
    return parser


def _load_config(db_path: str, config_path: str = "") -> PipelineConfig:
    if config_path:
        cfg_file = Path(config_path)
        if cfg_file.is_file():
            return PipelineConfig.from_json_file(cfg_file, db_path=db_path)
    default_cfg = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if default_cfg.is_file():
        return PipelineConfig.from_json_file(default_cfg, db_path=db_path)
    return PipelineConfig(db_path=db_path)


def run_cli(argv: Sequence[str], out: TextIO | None = None) -> int:
    """Execute CLI command and emit structured JSON to output stream."""
    stream = out if out is not None else sys.stdout
    parser = build_parser()
    args = parser.parse_args(list(argv))

    if args.command == "demo":
        cfg = _load_config(db_path=args.db)
        pipeline = CalciteMillPipeline(config=cfg)
        try:
            result = pipeline.run_demo()
            stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
            return 0 if result["parity_all_equal"] else 1
        finally:
            pipeline.close()

    if args.command == "bench":
        bench = PowderParityBenchService(shard_count=max(1, args.shards))
        report = bench.run_benchmark(items=args.items, batches=args.batches)
        payload = {
            "items": report.items,
            "batches": report.batches,
            "elapsed_ms": report.elapsed_ms,
            "throughput_items_per_sec": report.throughput_items_per_sec,
            "p95_batch_latency_ms": report.p95_batch_latency_ms,
            "peak_memory_kib": report.peak_memory_kib,
            "bytes_per_item": report.bytes_per_item,
            "memory_linear_ok": report.memory_linear_ok,
        }
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return 0 if report.memory_linear_ok else 1

    if args.command == "fault-replay":
        bench = PowderParityBenchService()
        report = bench.run_fault_replay(db_path=args.db)
        payload = {
            "all_passed": report.all_passed,
            "reference_fold_digest": report.parity_report.reference_fold_digest,
            "reference_grad_digest": report.parity_report.reference_grad_digest,
            "checks": [
                {
                    "check_name": chk.check_name,
                    "passed": chk.passed,
                    "detail": chk.detail,
                }
                for chk in report.checks
            ],
        }
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return 0 if report.all_passed else 1

    if args.command == "serve":
        cfg = _load_config(db_path=args.db, config_path=args.config)
        pipeline = CalciteMillPipeline(config=cfg)
        server = create_http_server(pipeline, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2


def main(argv: Sequence[str] | None = None) -> int:
    """Process entrypoint."""
    return run_cli(sys.argv[1:] if argv is None else argv)
