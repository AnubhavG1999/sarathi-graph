"""A fake sidecar: a unix socket server whose reply is produced by a callback (or that just sleeps)."""
from __future__ import annotations

import json
import os
import socket
import threading
import time


class FakeServer:
    def __init__(self, path: str, reply=None, sleep: float = 0.0) -> None:
        self.path = path
        self.reply = reply  # callable(req: dict) -> bytes
        self.sleep = sleep
        self.requests: list[dict] = []
        self._stop = threading.Event()
        self._s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if os.path.exists(path):
            os.unlink(path)
        self._s.bind(path)
        self._s.listen(16)
        self._s.settimeout(0.05)
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                c, _ = self._s.accept()
            except (socket.timeout, OSError):
                continue
            threading.Thread(target=self._one, args=(c,), daemon=True).start()

    def _one(self, c: socket.socket) -> None:
        try:
            c.settimeout(5)
            buf = b""
            while b"\n" not in buf:
                chunk = c.recv(65536)
                if not chunk:
                    break
                buf += chunk
            try:
                req = json.loads(buf.split(b"\n")[0])
            except Exception:
                req = {}
            self.requests.append(req)
            if self.sleep:
                end = time.monotonic() + self.sleep
                while time.monotonic() < end and not self._stop.is_set():
                    time.sleep(0.01)
            if self.reply is not None and not self._stop.is_set():
                c.sendall(self.reply(req))
        except OSError:
            pass
        finally:
            c.close()

    def close(self) -> None:
        self._stop.set()
        self._s.close()
        self._t.join(1)
        try:
            os.unlink(self.path)
        except OSError:
            pass


def ok_reply(model: str = "m", dim: int = 4):
    def f(req: dict) -> bytes:
        if req.get("op") == "ping":
            return (json.dumps({"ok": True, "model": model, "dim": dim}) + "\n").encode()
        n = len(req.get("texts", []))
        v = [1.0] + [0.0] * (dim - 1)
        return (json.dumps({"ok": True, "model": model, "dim": dim, "vectors": [v] * n}) + "\n").encode()
    return f
