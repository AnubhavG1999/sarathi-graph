"""Stdlib client for the sarathi-embed sidecar (unix socket, one JSON line each way) and a circuit breaker.

Every failure becomes EmbedError(code), code in {"down", "timeout", "bad_response", "error", "model_mismatch"}.
Nothing here ever raises anything else; callers fall back to literal-only recall.
"""
from __future__ import annotations

import json
import math
import os
import socket
import threading
import time
from typing import Callable, Optional, Protocol

MAX_RESPONSE = 64 * 1024 * 1024


class EmbedError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class Embedder(Protocol):
    model_id: str

    def embed(self, texts: list[str], kind: str, timeout: float) -> list[list[float]]: ...


class SocketEmbedder:
    def __init__(self, socket_path: str, model_id: str = "") -> None:
        self.socket_path = os.path.expanduser(str(socket_path))
        self.model_id = str(model_id or "")
        self.dim: Optional[int] = None

    def _call(self, req: dict, timeout: float) -> dict:
        if not os.path.exists(self.socket_path):
            raise EmbedError("down")  # fail fast, no wait
        deadline = time.monotonic() + max(0.001, float(timeout))

        def left() -> float:
            r = deadline - time.monotonic()
            if r <= 0:
                raise EmbedError("timeout")
            return r

        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(left())
            s.connect(self.socket_path)
            data = (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")
            s.settimeout(left())
            s.sendall(data)
            buf = bytearray()
            while True:
                s.settimeout(left())
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
                if b"\n" in chunk or len(buf) > MAX_RESPONSE:
                    break
        except EmbedError:
            raise
        except socket.timeout:
            raise EmbedError("timeout") from None
        except (FileNotFoundError, ConnectionRefusedError, ConnectionResetError, BrokenPipeError):
            raise EmbedError("down") from None
        except OSError:
            raise EmbedError("down") from None
        finally:
            try:
                s.close()
            except OSError:
                pass
        line = bytes(buf).split(b"\n", 1)[0]
        try:
            resp = json.loads(line.decode("utf-8"))
        except Exception:
            raise EmbedError("bad_response") from None
        if not isinstance(resp, dict):
            raise EmbedError("bad_response")
        if resp.get("ok") is not True:
            raise EmbedError("error")
        model = resp.get("model")
        if not isinstance(model, str) or not model:
            raise EmbedError("bad_response")
        if self.model_id and model != self.model_id:
            raise EmbedError("model_mismatch")
        return resp

    def ping(self, timeout: float = 0.25) -> str:
        resp = self._call({"op": "ping"}, timeout)
        dim = resp.get("dim")
        if not isinstance(dim, int) or dim <= 0:
            raise EmbedError("bad_response")
        if self.dim is not None and dim != self.dim:
            raise EmbedError("bad_response")
        self.dim = dim
        if not self.model_id:
            self.model_id = resp["model"]
        return resp["model"]

    def embed(self, texts: list[str], kind: str, timeout: float) -> list[list[float]]:
        if kind not in ("query", "passage"):
            raise EmbedError("error")
        texts = [str(t) for t in texts]
        resp = self._call({"op": "embed", "kind": kind, "texts": texts}, timeout)
        vecs, dim = resp.get("vectors"), resp.get("dim")
        if not isinstance(vecs, list) or len(vecs) != len(texts) or not isinstance(dim, int) or dim <= 0:
            raise EmbedError("bad_response")
        if self.dim is not None and dim != self.dim:
            raise EmbedError("bad_response")  # dim mismatch
        out: list[list[float]] = []
        for v in vecs:
            if not isinstance(v, list) or len(v) != dim:
                raise EmbedError("bad_response")
            try:
                fv = [float(x) for x in v]
            except (TypeError, ValueError):
                raise EmbedError("bad_response") from None
            if not all(math.isfinite(x) for x in fv):
                raise EmbedError("bad_response")
            out.append(fv)
        self.dim = dim
        if not self.model_id:
            self.model_id = resp["model"]
        return out


class Breaker:
    """After `fails` consecutive EmbedError on QUERY calls, open for `cooldown_s` (calls short-circuit to
    'breaker_open'). One success closes it and resets the count."""

    def __init__(self, fails: int = 3, cooldown_s: float = 300.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.fails = max(1, int(fails))
        self.cooldown_s = float(cooldown_s)
        self.clock = clock
        self._n = 0
        self._open_until = 0.0
        self._lock = threading.Lock()

    def is_open(self) -> bool:
        with self._lock:
            if self._open_until and self.clock() < self._open_until:
                return True
            if self._open_until:  # cooldown over: half-open, the next call decides
                self._open_until = 0.0
                self._n = self.fails - 1
            return False

    def success(self) -> None:
        with self._lock:
            self._n = 0
            self._open_until = 0.0

    def failure(self) -> bool:
        """Record one failure; True if this opened the breaker."""
        with self._lock:
            self._n += 1
            if self._n >= self.fails:
                self._open_until = self.clock() + self.cooldown_s
                return True
            return False
