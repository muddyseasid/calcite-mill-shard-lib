"""Entrypoint for `python3 -m calcite_mill_shard`."""

from __future__ import annotations

import sys

from calcite_mill_shard.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
