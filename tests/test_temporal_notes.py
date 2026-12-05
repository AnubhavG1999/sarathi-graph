"""Temporal notes (2.2.0): string-only golden equality, current-only injection, no embedding of past notes,
date-driven expiry, gate.py untouched. Synthetic data only; also runnable with unittest."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from plugin import semantic as _semantic
from plugin.index import GraphIndex, _parse
from temporal_harness import CONFIGS, StubEmbedder, run_scenarios, string_graph

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = Path(__file__).parent / "golden" / "string_only.json"
GATE_SHA256 = "2bcf2651c4f4c728911a0f934109970dc0212f6a3114d110e2580f3f85e4c76a"  # gate.py before 2.2.0


def temporal_graph():
    g = string_graph()
    g["nodes"]["Tobias Quill"]["notes"] = [
        "2025-01-02: works as a lighthouse engineer in Port Verane",
        {"id": "aaaa0001", "text": "GitHub handle is tquill-old", "recorded": "2025-03-10",
         "valid_to": "2025-04-01", "superseded_by": "aaaa0002"},
        {"id": "aaaa0002", "text": "GitHub handle is tquill", "recorded": "2025-04-01", "source": "chat"},
        {"id": "aaaa0003", "text": "still owns antique barometers", "recorded": "2025-05-20",
         "valid_to": "2025-09-01"},
        {"id": "aaaa0004", "text": "lives on Gull Island", "recorded": "2025-06-01", "valid_from": "2025-05-15",
         "valid_to": "2999-01-01"},
        {"id": "bad1"},                    # malformed: no text
        {"id": "bad2", "text": "   "},     # malformed: blank
        42,                                # junk is ignored, as before
    ]
    return g


def as_objects(graph):
    """Convert every dated string note to an object that displays identically (what a migration would do)."""
    for node in graph["nodes"].values():
        out = []
        for i, s in enumerate(node["notes"]):
            date, sep, text = s.partition(": ")
            if sep and len(date) == 10:
                out.append({"id": f"m{i:07d}", "text": text, "recorded": date})
            else:
                out.append(s)
        node["notes"] = out
    return graph


class TestGolden(unittest.TestCase):
    def test_string_only_byte_identical(self):
        """Injected text and decision logs for a string-only graph equal what the plugin produced before temporal
        notes existed (tests/golden/string_only.json, generated from the unmodified plugin)."""
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        got = json.loads(json.dumps(run_scenarios(string_graph()), ensure_ascii=False))
        self.assertEqual(set(got), set(CONFIGS))
        for c in CONFIGS:
            self.assertEqual(got[c]["injected"], golden[c]["injected"], c)
            self.assertEqual(got[c]["log"], golden[c]["log"], c)
            for a, b in zip(got[c]["injected"], golden[c]["injected"]):
                self.assertEqual(a.encode("utf-8"), b.encode("utf-8"))

    def test_object_notes_without_history_inject_identically(self):
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        got = json.loads(json.dumps(run_scenarios(as_objects(string_graph())), ensure_ascii=False))
        for c in CONFIGS:
            self.assertEqual(got[c]["injected"], golden[c]["injected"], c)
            self.assertEqual(got[c]["log"], golden[c]["log"], c)

    def test_gate_untouched(self):
        self.assertEqual(hashlib.sha256((ROOT / "plugin" / "gate.py").read_bytes()).hexdigest(), GATE_SHA256)


class TestCurrentOnly(unittest.TestCase):
    def test_parse_keeps_current_notes_only(self):
        n = _parse(temporal_graph(), today="2026-12-04")["Tobias Quill"]
        self.assertEqual(n.notes, (
            "2025-01-02: works as a lighthouse engineer in Port Verane",
            "2025-04-01: GitHub handle is tquill",
            "2025-06-01: lives on Gull Island (since 2025-05-15) (until 2999-01-01)",
        ))
        self.assertNotIn("barometers", n.terms)
        self.assertNotIn("tquill-old", " ".join(n.notes))

    def test_injection_is_current_only(self):
        configs = {"default": {}, "note_level": CONFIGS["note_level"]}
        res = run_scenarios(temporal_graph(), queries=["what is Toby's GitHub handle again",
                                                       "does Toby still have his barometers"], configs=configs)
        for c, r in res.items():
            text = "\n".join(r["injected"])
            self.assertIn("GitHub handle is tquill", text, c)
            self.assertNotIn("tquill-old", text, c)
            self.assertNotIn("barometers", text, c)
            self.assertNotIn("Correction", text, c)
            self.assertIn("lives on Gull Island", text, c)
            self.assertNotIn("bad", text, c)
            for line in r["log"]:  # logs carry metadata only, never note text
                self.assertNotIn("tquill", json.dumps(line), c)

    def test_past_notes_never_embedded(self):
        for max_notes in (12, 0):
            _semantic.reset_registry()
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "graph.json"
                p.write_text(json.dumps(temporal_graph()))
                gi = GraphIndex(p, today=lambda: "2026-12-04")
                gi.refresh()
                nodes, key = gi.snapshot_keyed()
                emb = StubEmbedder()
                calls = []
                orig = emb.embed
                emb.embed = lambda texts, kind, t: (calls.extend(texts), orig(texts, kind, t))[1]
                sem = _semantic.SemanticIndex(emb, Path(td) / "emb.json", max_notes=max_notes)
                sem.sync(nodes, key)
                self.assertTrue(sem.wait(10))
                embedded = " ".join(calls) + " " + " ".join(sem._texts.values())
                self.assertIn("GitHub handle is tquill", embedded)
                self.assertNotIn("tquill-old", embedded)
                self.assertNotIn("barometers", embedded)
                self.assertGreater(len((Path(td) / "emb.json").read_text()), 10)
        _semantic.reset_registry()

    def test_message_restating_ended_fact_recalls_nothing(self):
        cfg = {"low": {}}  # production defaults
        q = "who still owns antique barometers"
        ended = run_scenarios(temporal_graph(), queries=[q], configs=cfg)["low"]["injected"][0]
        g = temporal_graph()
        g["nodes"]["Tobias Quill"]["notes"][3].pop("valid_to")  # same fact, still current
        live = run_scenarios(g, queries=[q], configs=cfg)["low"]["injected"][0]
        self.assertIn("barometers", live)
        self.assertEqual(ended, "")


class TestExpiry(unittest.TestCase):
    def test_note_expires_without_file_change(self):
        day = ["2026-12-04"]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "graph.json"
            g = string_graph()
            g["nodes"]["Marisol Fenwick"]["notes"].append(
                {"id": "x1", "text": "visiting Lisbon", "recorded": "2026-12-01", "valid_to": "2026-12-10"})
            p.write_text(json.dumps(g))
            gi = GraphIndex(p, today=lambda: day[0])
            self.assertTrue(gi.refresh())
            v1, k1 = gi.version, gi.content_key
            self.assertIn("visiting Lisbon", " ".join(gi.nodes["Marisol Fenwick"].notes))
            day[0] = "2026-12-09"
            self.assertFalse(gi.refresh())
            self.assertEqual(gi.version, v1)
            day[0] = "2026-12-10"
            self.assertTrue(gi.refresh())
            self.assertNotIn("visiting Lisbon", " ".join(gi.nodes["Marisol Fenwick"].notes))
            self.assertNotEqual(gi.content_key, k1)
            self.assertFalse(gi.refresh())  # nothing left to expire: back to mtime-only checks

    def test_string_only_graph_never_reparses_on_unchanged_file(self):
        day = ["2026-12-04"]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "graph.json"
            p.write_text(json.dumps(string_graph()))
            gi = GraphIndex(p, today=lambda: day[0])
            self.assertTrue(gi.refresh())
            day[0] = "2030-01-01"
            self.assertFalse(gi.refresh())
            self.assertEqual(gi.version, 1)


if __name__ == "__main__":
    unittest.main()
