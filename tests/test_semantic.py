"""select_semantic (pure), chunking, ranking, and the persistent vector cache."""
from __future__ import annotations

import json
import os
import stat

from conftest import StubEmbedder, EmbedError
from plugin.index import _parse
from plugin.semantic import SemanticIndex, SemHit, node_chunks, select_semantic


def H(*pairs):
    return [SemHit(n, s) for n, s in pairs]


# ---------------------------------------------------------------- selection
def test_below_cutoff_none():
    hits, diag = select_semantic(H(("A", .79), ("B", .5)), exclude=set(), cutoff=.8, margin=.04, top_k=1)
    assert hits == [] and diag["top"][0] == ["A", 0.79]


def test_margin_too_small_none():
    hits, diag = select_semantic(H(("A", .85), ("B", .83)), exclude=set(), cutoff=.8, margin=.04, top_k=1)
    assert hits == [] and diag["margin"] == 0.02


def test_accept():
    hits, _ = select_semantic(H(("A", .85), ("B", .70)), exclude=set(), cutoff=.8, margin=.04, top_k=1)
    assert [h.node for h in hits] == ["A"]


def test_top_k2_stops_at_first_reject():
    r = H(("A", .95), ("B", .90), ("C", .89), ("D", .50))
    hits, _ = select_semantic(r, exclude=set(), cutoff=.8, margin=.04, top_k=2)
    assert [h.node for h in hits] == ["A"]  # B rejected (margin .01) -> stop
    r = H(("A", .95), ("B", .90), ("C", .70), ("D", .50))
    hits, _ = select_semantic(r, exclude=set(), cutoff=.8, margin=.04, top_k=2)
    assert [h.node for h in hits] == ["A", "B"]


def test_excluded_dropped_but_count_in_margin():
    # A is excluded (already injected / literal) but still makes B's lead over C irrelevant: A is index 0.
    r = H(("A", .90), ("B", .89), ("C", .60))
    hits, diag = select_semantic(r, exclude={"A"}, cutoff=.8, margin=.04, top_k=2)
    assert hits == []  # A accepted-but-dropped? no: A's margin over B is .01 -> rejected -> stop
    r = H(("A", .95), ("B", .90), ("C", .60))
    hits, _ = select_semantic(r, exclude={"A"}, cutoff=.8, margin=.04, top_k=2)
    assert [h.node for h in hits] == ["B"]  # A dropped silently, B judged against C
    hits, _ = select_semantic(r, exclude={"A"}, cutoff=.8, margin=.04, top_k=1)
    assert hits == []  # A used the only slot of the stop rule


def test_excluded_runner_up_keeps_weak_top_silent():
    # Without counting the excluded runner-up, B (.86) would look decisive over C (.60).
    r = H(("B", .86), ("A", .85), ("C", .60))
    hits, _ = select_semantic(r, exclude={"A"}, cutoff=.8, margin=.04, top_k=1)
    assert hits == []


def test_single_candidate_margin_vs_zero():
    hits, diag = select_semantic(H(("A", .81)), exclude=set(), cutoff=.8, margin=.04, top_k=1)
    assert [h.node for h in hits] == ["A"] and diag["margin"] == 0.81


def test_empty():
    assert select_semantic([], exclude=set(), cutoff=.8, margin=.04, top_k=1) == ([], {"top": [], "margin": None})


# ---------------------------------------------------------------- chunks / rank
GRAPH = {"nodes": {
    "Sam Ortiz": {"type": "person", "aliases": ["Sammy"], "notes": ["2026-01-01: goes climbing on sundays at the gym",
                                                                   "2026-02-01: works in fintech"]},
    "Priya Nair": {"type": "person", "notes": ["2026-01-01: sister in law, loves baking bread"]},
    "Hiking": {"type": "interest", "notes": ["2026-01-01: favourite trails in the mountains"]},
}, "edges": [{"a": "Sam Ortiz", "rel": "friend of", "b": "Priya Nair"}]}


def nodes():
    return _parse(json.loads(json.dumps(GRAPH)))


def test_node_chunks_shape():
    n = nodes()["Sam Ortiz"]
    ch = node_chunks(n, 12)
    assert ch[0].startswith("Sam Ortiz (person). Also called: Sammy. Related: Sam Ortiz friend of Priya Nair")
    assert ch[1] == "Sam Ortiz: goes climbing on sundays at the gym"  # date prefix stripped
    assert len(node_chunks(n, 1)) == 2  # card + most recent note only
    assert node_chunks(n, 1)[1] == "Sam Ortiz: works in fintech"
    long = _parse({"nodes": {"X": {"type": "t", "notes": ["y" * 900], "aliases": ["a" * 900]}}})["X"]
    assert all(len(c) <= 600 for c in node_chunks(long))
    assert len(node_chunks(long)[1]) <= 500


def test_indirect_reference_via_note_chunk(tmp_path, stub):
    sem = SemanticIndex(stub, tmp_path / "emb.json")
    sem.sync(nodes(), 1)
    assert sem.wait(5)
    q = stub.embed(["that guy I climb with"], "query", 1)[0]
    ranked = sem.rank(q)
    assert ranked[0].node == "Sam Ortiz"
    # max over chunks: the climbing note alone scores higher than the card
    from stub_embedder import vector
    card = vector(node_chunks(nodes()["Sam Ortiz"])[0])
    assert ranked[0].sim > sum(a * b for a, b in zip(q, card))


# ---------------------------------------------------------------- cache
def build(tmp_path, emb, ns=None, version=1, path=None):
    sem = SemanticIndex(emb, path or tmp_path / "c" / "emb.json")
    sem.sync(ns or nodes(), version)
    assert sem.wait(5)
    return sem


def test_cache_persists(tmp_path):
    a = StubEmbedder(error_cls=EmbedError)
    build(tmp_path, a)
    assert a.texts_embedded == 7  # 3 cards + 4 notes
    b = StubEmbedder(error_cls=EmbedError)
    sem = build(tmp_path, b)
    assert b.calls["passage"] == 0 and sem.ready_nodes() == 3


def test_edit_one_note_reembeds_one_chunk(tmp_path):
    build(tmp_path, StubEmbedder(error_cls=EmbedError))
    g = json.loads(json.dumps(GRAPH))
    g["nodes"]["Hiking"]["notes"][0] = "2026-01-01: favourite trails near the coast"
    b = StubEmbedder(error_cls=EmbedError)
    build(tmp_path, b, ns=_parse(g))
    assert b.texts_embedded == 1


def test_new_version_triggers_sync_same_version_does_not(tmp_path):
    emb = StubEmbedder(error_cls=EmbedError)
    sem = build(tmp_path, emb)
    n = emb.calls["passage"]
    sem.sync(nodes(), 1)
    sem.wait(5)
    assert emb.calls["passage"] == n
    g = json.loads(json.dumps(GRAPH))
    g["nodes"]["New Node"] = {"type": "project", "notes": []}
    sem.sync(_parse(g), 2)
    sem.wait(5)
    assert emb.calls["passage"] == n + 1 and sem.ready_nodes() == 4


def test_cache_pruned_to_current_chunks(tmp_path):
    p = tmp_path / "c" / "emb.json"
    build(tmp_path, StubEmbedder(error_cls=EmbedError), path=p)
    g = json.loads(json.dumps(GRAPH))
    del g["nodes"]["Hiking"]
    build(tmp_path, StubEmbedder(error_cls=EmbedError), ns=_parse(g), path=p)
    assert len(json.loads(p.read_text())["items"]) == 5


def test_model_change_ignores_file(tmp_path):
    p = tmp_path / "c" / "emb.json"
    build(tmp_path, StubEmbedder("model-a", error_cls=EmbedError), path=p)
    b = StubEmbedder("model-b", error_cls=EmbedError)
    build(tmp_path, b, path=p)
    assert b.texts_embedded == 7
    assert json.loads(p.read_text())["model"] == "model-b"


def test_corrupt_file_rebuilds(tmp_path):
    p = tmp_path / "c" / "emb.json"
    p.parent.mkdir()
    p.write_text("{not json")
    b = StubEmbedder(error_cls=EmbedError)
    sem = build(tmp_path, b, path=p)
    assert b.texts_embedded == 7 and sem.ready_nodes() == 3
    assert json.loads(p.read_text())["model"] == b.model_id


def test_file_mode_and_no_temp_left(tmp_path):
    p = tmp_path / "c" / "emb.json"
    build(tmp_path, StubEmbedder(error_cls=EmbedError), path=p)
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    assert [x.name for x in p.parent.iterdir()] == ["emb.json"]


def test_cache_dir_created_0700(tmp_path):
    p = tmp_path / "newdir" / "emb.json"
    build(tmp_path, StubEmbedder(error_cls=EmbedError), path=p)
    assert stat.S_IMODE(os.stat(p.parent).st_mode) == 0o700


def test_in_memory_vectors_pruned_after_pass(tmp_path):
    emb = StubEmbedder(error_cls=EmbedError)
    sem = build(tmp_path, emb)
    assert len(sem._vecs) == 7
    g = json.loads(json.dumps(GRAPH))
    del g["nodes"]["Hiking"]  # 2 chunks gone
    g["nodes"]["Priya Nair"]["notes"][0] = "2026-01-01: sister in law, now into pottery"  # 1 replaced
    sem.sync(_parse(g), 2)
    assert sem.wait(5)
    assert set(sem._vecs) == set(sem._texts) and len(sem._vecs) == 5


class _TimedLock:
    """Wraps a Lock and records the longest time it was held."""

    def __init__(self):
        import threading
        import time
        self._l, self._t, self.max_hold, self._since = threading.Lock(), time.perf_counter, 0.0, 0.0

    def __enter__(self):
        self._l.acquire()
        self._since = self._t()
        return self

    def __exit__(self, *exc):
        self.max_hold = max(self.max_hold, self._t() - self._since)
        self._l.release()


def test_cache_write_does_not_hold_lock_while_serializing(tmp_path):
    # ~1000 x 384 floats; rounding + JSON must happen outside the index lock
    import random
    rnd = random.Random(1)
    sem = SemanticIndex(StubEmbedder(error_cls=EmbedError), tmp_path / "c" / "emb.json")
    keys = [f"k{i}" for i in range(1000)]
    sem._texts = {k: "t" for k in keys}
    sem._vecs = {k: [rnd.random() for _ in range(384)] for k in keys}
    sem._dim = 384
    sem._lock = _TimedLock()
    import time
    t = time.perf_counter()
    sem._write_cache()
    total = time.perf_counter() - t
    assert len(json.loads((tmp_path / "c" / "emb.json").read_text())["items"]) == 1000
    assert sem._lock.max_hold < 0.02 and sem._lock.max_hold < total / 5, (sem._lock.max_hold, total)


def test_registry_key_includes_max_notes(tmp_path, stub):
    from plugin import semantic as sm
    f = lambda sock, model: stub  # noqa: E731
    a = sm.get_index("g", "s", "m", factory=f, cache_dir=tmp_path, max_notes=12)
    assert sm.get_index("g", "s", "m", factory=f, cache_dir=tmp_path, max_notes=12) is a
    b = sm.get_index("g", "s", "m", factory=f, cache_dir=tmp_path, max_notes=3)
    assert b is not a and b.max_notes == 3
    assert len(sm._REGISTRY) == 1  # the stale max_notes=12 index is dropped


def test_failed_build_keeps_running_and_retries(tmp_path, monkeypatch):
    from plugin import semantic as sm
    emb = StubEmbedder(error_cls=EmbedError)
    emb.fail = "down"
    sem = SemanticIndex(emb, tmp_path / "emb.json")
    sem.sync(nodes(), 1)
    assert sem.wait(5)
    assert sem.ready_nodes() == 0 and sem.last_error == "down"
    assert not (tmp_path / "emb.json").exists()
    emb.fail = None
    sem.sync(nodes(), 1)  # too soon: no retry
    sem.wait(5)
    assert sem.ready_nodes() == 0
    monkeypatch.setattr(sm, "RETRY_AFTER_S", 0.0)
    sem.sync(nodes(), 1)
    assert sem.wait(5)
    assert sem.ready_nodes() == 3
