"""One-time model download into a cache dir (the only network step). Usage:
    sidecar/.venv/bin/python sidecar/download_models.py --cache-dir DIR [--model NAME ...]
Prints load time and vector dim per model."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sarathi_embed.server import Model  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--model", action="append", default=[])
    a = ap.parse_args()
    for name in a.model or ["BAAI/bge-small-en-v1.5"]:
        t0 = time.perf_counter()
        m = Model(name, os.path.expanduser(a.cache_dir))
        print(f"{name}: dim={m.dim} ready in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
