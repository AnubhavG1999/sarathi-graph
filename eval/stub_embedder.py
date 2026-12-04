"""Deterministic stub embedder: hashed bag-of-words with a small synonym table. No network, no numpy.

Used by tests and by `run_eval.py --stub-embedder`. Similarities are NOT on the same scale as a real model,
so thresholds tuned against the stub mean nothing for production.
"""
from __future__ import annotations

import hashlib
import math
import re
import threading

DIM = 512
STOP = frozenset("""
i me my mine we our you your he she they them it its is am are was were be been do did does have has had will
would can could should what how who where when why which a an the of to in on at for with about from by and or
but so if as up out just really very ok okay hey hi hello thanks please today yesterday tomorrow now going get got
s t d ll re ve m that this those these again guy also called related
""".split())
SYNONYMS = {
    "climb": "climbing", "climbs": "climbing", "bouldering": "climbing", "boulder": "climbing",
    "relocating": "relocate", "relocation": "relocate", "move": "relocate", "moving": "relocate",
    "marathon": "running", "run": "running", "runner": "running",
    "bake": "baking", "baked": "baking",
    "teacher": "teach", "teaches": "teach", "lessons": "lesson",
}


def words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"\w+", str(text).casefold()):
        w = SYNONYMS.get(w, w)
        if w not in STOP and not w.isdigit():
            out.append(w)
    return out


def bucket(w: str) -> int:
    return int.from_bytes(hashlib.sha1(w.encode("utf-8")).digest()[:4], "big") % DIM


def vector(text: str) -> list[float]:
    v = [0.0] * DIM
    for w in set(words(text)):
        v[bucket(w)] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class StubEmbedder:
    """Embedder protocol. `fail` may be set to an EmbedError code to simulate sidecar failures."""

    def __init__(self, model_id: str = "stub-bow-512", error_cls: type[Exception] = RuntimeError) -> None:
        self.model_id = model_id
        self.error_cls = error_cls  # pass the plugin's EmbedError so failures look like sidecar failures
        self.calls = {"query": 0, "passage": 0}
        self.texts_embedded = 0
        self.fail: str | None = None
        self._lock = threading.Lock()

    def embed(self, texts: list[str], kind: str, timeout: float) -> list[list[float]]:
        with self._lock:
            self.calls[kind] = self.calls.get(kind, 0) + 1
            self.texts_embedded += len(texts) if kind == "passage" else 0
        if self.fail:
            raise self.error_cls(self.fail)
        return [vector(t) for t in texts]
