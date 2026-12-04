"""sarathi-embed: local embedding sidecar for sarathi-graph recall v2.

Unix socket only (no TCP of any kind). One request per connection: one newline-terminated UTF-8 JSON line in,
one JSON line out.

  -> {"op":"ping"}
  <- {"ok":true,"model":"BAAI/bge-small-en-v1.5","dim":384}
  -> {"op":"embed","kind":"query"|"passage","texts":["..."]}
  <- {"ok":true,"model":"...","dim":384,"vectors":[[...], ...]}   # L2-normalized, 6 dp
  <- {"ok":false,"error":"<short code>"}

The log records op, kind, n_texts, ms and error codes only. Never text.
"""
from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import os
import signal
import socketserver
import stat
import sys
import threading
import time
from pathlib import Path

MAX_REQUEST = 512 * 1024
MAX_TEXTS = 1024
MAX_TEXT_CHARS = 2000

# Per-model instruction prefixes. fastembed 0.9.1 does NOT add these itself (query_embed == embed for ONNX
# dense models), so the sidecar applies them. Keys are model ids; values are (query_prefix, passage_prefix).
# bge-small-en-v1.5: the optional retrieval instruction ("Represent this sentence for searching relevant
# passages: ") scored WORSE on the synthetic eval (short node chunks, chatty queries), so it is off by default;
# try it with --query-prefix "<text>". e5 models require "query: " / "passage: ".
BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "
PREFIXES: dict[str, tuple[str, str]] = {
    "BAAI/bge-small-en-v1.5": ("", ""),
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
}

# Models fastembed does not ship in its registry, added as custom ONNX models (HF repo with onnx/model.onnx).
CUSTOM_MODELS: dict[str, dict] = {
    "intfloat/multilingual-e5-small": {"hf": "intfloat/multilingual-e5-small", "dim": 384, "pooling": "MEAN",
                                       "model_file": "onnx/model.onnx", "size_in_gb": 0.47},
}

log = logging.getLogger("sarathi_embed")


class Model:
    def __init__(self, name: str, cache_dir: str, threads: int = 2, query_prefix: str = "auto") -> None:
        from fastembed import TextEmbedding  # imported here so --help works without the venv

        if name in CUSTOM_MODELS and name not in {m["model"] for m in TextEmbedding.list_supported_models()}:
            from fastembed.common.model_description import ModelSource, PoolingType
            spec = CUSTOM_MODELS[name]
            TextEmbedding.add_custom_model(
                model=name, pooling=getattr(PoolingType, spec["pooling"]), normalization=True,
                sources=ModelSource(hf=spec["hf"]), dim=spec["dim"], model_file=spec["model_file"],
                size_in_gb=spec["size_in_gb"])
        self.name = name
        self.model = TextEmbedding(model_name=name, cache_dir=cache_dir, threads=threads)
        qp, pp = PREFIXES.get(name, ("", ""))
        if query_prefix != "auto":
            qp = "" if query_prefix == "none" else query_prefix
        self.qp, self.pp = qp, pp
        self.lock = threading.Lock()  # one inference at a time (predictable latency, bounded memory)
        v = self.embed(["warm up"], "query")
        self.dim = len(v[0])

    def embed(self, texts: list[str], kind: str) -> list[list[float]]:
        texts = [t[:MAX_TEXT_CHARS] for t in texts]
        pre = self.qp if kind == "query" else self.pp
        texts = [pre + t for t in texts]
        with self.lock:
            vecs = list(self.model.passage_embed(texts) if kind == "passage" else self.model.query_embed(texts))
        out = []
        for v in vecs:
            n = float((v * v).sum()) ** 0.5 or 1.0
            out.append([round(float(x) / n, 6) for x in v])
        return out


def handle_request(model: Model, raw: bytes) -> dict:
    if len(raw) > MAX_REQUEST:
        return {"ok": False, "error": "too_large"}
    try:
        req = json.loads(raw.decode("utf-8"))
    except Exception:
        return {"ok": False, "error": "bad_request"}
    if not isinstance(req, dict):
        return {"ok": False, "error": "bad_request"}
    op = req.get("op")
    if op == "ping":
        return {"ok": True, "model": model.name, "dim": model.dim}
    if op != "embed":
        return {"ok": False, "error": "bad_op"}
    kind, texts = req.get("kind"), req.get("texts")
    if kind not in ("query", "passage") or not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
        return {"ok": False, "error": "bad_request"}
    if len(texts) > MAX_TEXTS:
        return {"ok": False, "error": "too_large"}
    if not texts:
        return {"ok": True, "model": model.name, "dim": model.dim, "vectors": []}
    vecs = model.embed(texts, kind)
    return {"ok": True, "model": model.name, "dim": model.dim, "vectors": vecs}


class Handler(socketserver.StreamRequestHandler):
    timeout = 10  # per-connection socket timeout (a stuck client can't hold a thread forever)

    def handle(self) -> None:
        t0 = time.perf_counter()
        op, kind, n, err = "?", None, 0, None
        try:
            raw = self.rfile.readline(MAX_REQUEST + 1)
            if len(raw) > MAX_REQUEST and not raw.endswith(b"\n"):
                resp = {"ok": False, "error": "too_large"}
            else:
                try:
                    req = json.loads(raw.decode("utf-8"))
                    op = req.get("op") if isinstance(req, dict) and req.get("op") in ("ping", "embed") else "?"
                    kind = req.get("kind") if isinstance(req, dict) else None
                    n = len(req.get("texts") or []) if isinstance(req, dict) and isinstance(req.get("texts"), list) else 0
                except Exception:
                    pass
                resp = handle_request(self.server.model, raw.rstrip(b"\n"))  # type: ignore[attr-defined]
            if not resp.get("ok"):
                err = resp.get("error")
        except Exception as e:
            resp, err = {"ok": False, "error": "internal"}, "internal:" + type(e).__name__
        try:
            self.wfile.write((json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8"))
        except Exception:
            err = err or "write_failed"
        log.info(json.dumps({"op": op, "kind": kind if kind in ("query", "passage") else None, "n_texts": n,
                             "ms": round((time.perf_counter() - t0) * 1000, 1), **({"error": err} if err else {})}))


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    allow_reuse_address = False


def _check_run_dir(d: Path) -> None:
    """The socket's directory must be a private dir we own. Create it 0700 if missing; never chmod an existing one
    (a typo like --socket /tmp/x.sock must not lock down a shared directory) - refuse to start instead."""
    try:
        d.mkdir(mode=0o700, parents=False)
    except FileExistsError:
        pass
    except FileNotFoundError:
        d.parent.mkdir(parents=True, exist_ok=True)
        d.mkdir(mode=0o700, exist_ok=True)
    st = os.lstat(d)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise SystemExit(f"refusing to start: socket dir {d} is not a real directory")
    if st.st_uid != os.getuid():
        raise SystemExit(f"refusing to start: socket dir {d} is not owned by uid {os.getuid()}")
    if st.st_mode & 0o077:
        raise SystemExit(f"refusing to start: socket dir {d} is accessible by group/others "
                         f"(mode {stat.S_IMODE(st.st_mode):o}); use a 0700 directory")


def _prepare_socket(path: Path) -> None:
    _check_run_dir(path.parent)
    try:
        st = os.lstat(path)
        if stat.S_ISSOCK(st.st_mode):
            path.unlink()  # stale socket from a previous run
        else:
            raise SystemExit(f"refusing to replace non-socket file at {path}")
    except FileNotFoundError:
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="sarathi-embed sidecar (unix socket only)")
    ap.add_argument("--socket", default="~/.hermes/run/sarathi-embed.sock")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--cache-dir", default="~/.hermes/tools/sarathi-embed/models")
    ap.add_argument("--log", default="~/.hermes/logs/sarathi-embed.log")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--query-prefix", default="auto", help="'auto' (per-model table), 'none', or literal text")
    ap.add_argument("--foreground", action="store_true", help="also log to stderr")
    ap.add_argument("--offline", action="store_true", help="set HF_HUB_OFFLINE=1 (load from --cache-dir only)")
    a = ap.parse_args(argv)

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if a.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    logp = Path(os.path.expanduser(a.log))
    logp.parent.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.handlers.RotatingFileHandler(logp, maxBytes=1_000_000, backupCount=1)]
    if a.foreground:
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=handlers)

    sock = Path(os.path.expanduser(a.socket))
    t0 = time.perf_counter()
    model = Model(a.model, os.path.expanduser(a.cache_dir), threads=a.threads, query_prefix=a.query_prefix)
    load_ms = round((time.perf_counter() - t0) * 1000, 1)
    _prepare_socket(sock)
    old = os.umask(0o177)
    try:
        srv = Server(str(sock), Handler)
    finally:
        os.umask(old)
    os.chmod(sock, 0o600)
    srv.model = model  # type: ignore[attr-defined]
    log.info(json.dumps({"op": "start", "model": model.name, "dim": model.dim, "load_ms": load_ms, "pid": os.getpid()}))

    def _stop(*_: object) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        srv.serve_forever(poll_interval=0.5)
    finally:
        srv.server_close()
        try:
            if os.path.exists(sock) and stat.S_ISSOCK(os.lstat(sock).st_mode):
                sock.unlink()
        except OSError:
            pass
        log.info(json.dumps({"op": "stop"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
