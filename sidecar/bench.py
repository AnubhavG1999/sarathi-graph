"""Benchmark the sidecar: cold start, RSS, query latency (client round trip), passage throughput, and query
latency while a passage build is running. Spawns its own server on a temp socket and stops it at the end.

    sidecar/.venv/bin/python -I sidecar/bench.py --model BAAI/bge-small-en-v1.5 --cache-dir sidecar/models
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("sg_embed_client", HERE.parent / "plugin" / "embed_client.py")
ec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ec)  # type: ignore[union-attr]

QUERIES = ["that guy I go climbing with on sundays", "what does my sister in law like to bake",
           "remind me to call the bank at five", "Sam er sathe climbing e jabo kal",
           "the menu bar app keeps crashing after the update", "which model should I use for builds"]


def rss_mb(pid: int) -> float:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return round(int(out) / 1024, 1) if out else -1.0


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(p * len(xs)))], 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--cache-dir", default=str(HERE / "models"))
    ap.add_argument("--n-queries", type=int, default=200)
    ap.add_argument("--n-passages", type=int, default=1000)
    a = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="sg-bench-"))
    sock = tmp / "run" / "embed.sock"
    t0 = time.perf_counter()
    proc = subprocess.Popen([sys.executable, "-I", str(HERE / "sarathi_embed" / "server.py"), "--socket", str(sock),
                             "--model", a.model, "--cache-dir", a.cache_dir, "--log", str(tmp / "embed.log"),
                             "--offline"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    emb = ec.SocketEmbedder(str(sock), a.model)
    try:
        while True:
            try:
                emb.ping(0.5)
                break
            except ec.EmbedError:
                if proc.poll() is not None or time.perf_counter() - t0 > 120:
                    print("server failed to start")
                    return 1
                time.sleep(0.02)
        cold = time.perf_counter() - t0
        rss_idle = rss_mb(proc.pid)

        lat = []
        for i in range(a.n_queries):
            t = time.perf_counter()
            emb.embed([QUERIES[i % len(QUERIES)] + f" {i}"], "query", 1.0)
            lat.append((time.perf_counter() - t) * 1000)

        passages = [f"Person {i}: note number {i} about climbing, baking, work, travel and family plans." for i in range(a.n_passages)]
        t = time.perf_counter()
        for i in range(0, len(passages), 64):
            emb.embed(passages[i:i + 64], "passage", 60.0)
        p_s = time.perf_counter() - t
        rss_after = rss_mb(proc.pid)

        # query latency while a passage build is running (the server serializes inference)
        stop = threading.Event()

        def builder() -> None:
            while not stop.is_set():
                emb2 = ec.SocketEmbedder(str(sock), a.model)
                emb2.embed(passages[:64], "passage", 60.0)

        th = threading.Thread(target=builder, daemon=True)
        th.start()
        time.sleep(0.2)
        busy, timeouts = [], 0
        for i in range(50):
            t = time.perf_counter()
            try:
                emb.embed([QUERIES[i % len(QUERIES)]], "query", 0.25)
                busy.append((time.perf_counter() - t) * 1000)
            except ec.EmbedError:
                timeouts += 1
        stop.set()
        th.join(30)

        print(f"model={a.model}")
        print(f"cold_start_s={cold:.2f} (spawn -> first successful ping, model cached on disk)")
        print(f"rss_mb idle={rss_idle} after_1000_passages={rss_after}")
        print(f"query_ms n={len(lat)} p50={pct(lat, .5)} p95={pct(lat, .95)} max={round(max(lat), 2)} mean={round(statistics.mean(lat), 2)}")
        print(f"passages n={a.n_passages} batch=64 total_s={p_s:.2f} per_passage_ms={p_s * 1000 / a.n_passages:.2f}")
        print(f"query_ms_during_build n={len(busy)} p50={pct(busy, .5) if busy else None} "
              f"p95={pct(busy, .95) if busy else None} timeouts_at_250ms={timeouts}")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
