"""Eval v2: case format, split, bootstrap, sign test, paired comparison, note-level scoring, labelling helper.

Written with unittest only, so it runs both under pytest (CI) and with `python -m unittest discover -s tests -p
'test_eval_v2.py'` where pytest is not installed. Synthetic data only.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import random
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
FIX = EVAL / "fixtures"
GRAPH = FIX / "graph.json"
CASES_V1 = FIX / "cases.jsonl"
CASES_V2 = FIX / "cases_v2.jsonl"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(modname: str, filename: str):
    if modname in sys.modules:
        return sys.modules[modname]
    spec = importlib.util.spec_from_file_location(modname, EVAL / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


cases_mod = _load("sarathi_eval_cases", "cases.py")
split_mod = _load("sarathi_eval_split", "split.py")
stats = _load("sarathi_eval_stats", "evalstats.py")
compare_mod = _load("sarathi_eval_compare", "compare.py")
adapter = _load("sarathi_eval_inject_adapter", "inject_adapter.py")
label_mod = _load("sarathi_eval_label", "label.py")


def _rows(path: Path) -> list:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


GRAPH_TEXT_NAMES = " ".join(json.loads(GRAPH.read_text(encoding="utf-8"))["nodes"]).lower()
GRAPH_TEXT = GRAPH.read_text(encoding="utf-8").lower()
ALL_MESSAGES = [r["message"] for r in _rows(CASES_V1) + _rows(CASES_V2)]
NOTES = [r["expected_note"] for r in _rows(CASES_V2) if r.get("expected_note")]
HARNESS_WORDS = {"notification", "semantic", "literal", "combined", "precision", "recommendation", "session",
                 "holdout", "relevant", "comparison", "untagged", "interest", "decision", "project"}
DISTINCTIVE = sorted({w for m in ALL_MESSAGES for w in re.findall(r"[^\W\d_]{7,}", m.lower())
                      if w not in GRAPH_TEXT and w not in HARNESS_WORDS})


def assert_no_text(tc: unittest.TestCase, out: str) -> None:
    low = out.lower()
    for m in ALL_MESSAGES:
        tc.assertNotIn(m, out)
    leaked = [w for w in DISTINCTIVE if re.search(rf"\b{re.escape(w)}\b", low)]
    tc.assertEqual(leaked, [])
    for n in NOTES:  # note substrings come from note text; they must not be echoed either
        if n.lower() not in GRAPH_TEXT_NAMES:
            tc.assertNotIn(n.lower(), low)
    tc.assertGreater(len(DISTINCTIVE), 30)  # the check has teeth


def run_eval(*args: str, cases: Path = CASES_V2, ok: bool = True) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-I", str(EVAL / "run_eval.py"), "--graph", str(GRAPH), "--cases", str(cases),
           "--owner-node", "Arjun Mehta", *args]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if ok:
        assert r.returncode == 0, r.stderr
    return r


# ---------------------------------------------------------------------------------------------- case format
class CaseFormatTest(unittest.TestCase):
    def test_v1_file_loads_unchanged(self):
        raw = _rows(CASES_V1)
        cs = cases_mod.load_cases(CASES_V1)
        self.assertEqual(len(cs), len(raw))
        for r, c in zip(raw, cs):
            self.assertEqual(c["message"], r["message"])
            self.assertEqual(c["expected"], r["expected"])
            self.assertEqual(c["primary_tag"], r["tag"])
            self.assertEqual(c["tags"], [r["tag"]])
            self.assertIsNone(c["expected_note"])
            self.assertRegex(c["id"], r"^m[0-9a-f]{12}(~\d+)?$")
        self.assertEqual(len({c["id"] for c in cs}), len(cs))

    def test_minimal_row_and_defaults(self):
        c = cases_mod.normalize({"message": "hello there"}, 1)
        self.assertEqual((c["expected"], c["tags"], c["primary_tag"]), ([], ["noise"], "noise"))
        c = cases_mod.normalize({"message": "x", "expected": ["A"]}, 1)
        self.assertEqual(c["primary_tag"], "untagged")
        c = cases_mod.normalize({"message": "x", "expected": "A", "tag": "t1", "tags": ["t2", "t1"]}, 1)
        self.assertEqual((c["expected"], c["tags"], c["primary_tag"]), (["A"], ["t1", "t2"], "t1"))

    def test_derived_id_is_stable_and_textless(self):
        msg = "Remind me about the orchard visit"
        a, b = cases_mod.derive_id(msg), cases_mod.derive_id(msg)
        self.assertEqual(a, b)
        self.assertNotEqual(a, cases_mod.derive_id(msg + "!"))
        self.assertNotIn("orchard", a)
        self.assertEqual(len(a), 13)

    def test_explicit_ids_and_duplicates(self):
        cs = cases_mod.load_cases(CASES_V2)
        ids = [c["id"] for c in cs]
        self.assertEqual(ids[0], "v2-001")
        self.assertEqual(len(set(ids)), len(ids))
        dup = [i for i in ids if i.endswith("~2")]
        self.assertEqual(len(dup), 1)
        self.assertIn(dup[0][:-2], ids)

    def test_errors_never_carry_text(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.jsonl"
            p.write_text('{"message": "secret orchard words", "expected": 5}\n', encoding="utf-8")
            with self.assertRaises(ValueError) as cm:
                cases_mod.load_cases(p)
            self.assertNotIn("orchard", str(cm.exception))
            p.write_text('{"message": "secret orchard words"\n', encoding="utf-8")
            with self.assertRaises(ValueError) as cm:
                cases_mod.load_cases(p)
            self.assertNotIn("orchard", str(cm.exception))

    def test_tag_filter_uses_all_tags(self):
        cs = cases_mod.load_cases(CASES_V2)
        sel = [c for c in cs if cases_mod.matches_tags(c, ["person"])]
        self.assertTrue(sel and all("person" in c["tags"] for c in sel))
        self.assertTrue(any(c["primary_tag"] != "person" for c in sel))


# ---------------------------------------------------------------------------------------------- split
def synthetic_cases(n_per_tag: dict, prefix: str = "c") -> list:
    out = []
    for tag, n in n_per_tag.items():
        for i in range(n):
            out.append({"id": f"{prefix}-{tag}-{i}", "primary_tag": tag, "tags": [tag]})
    return out


class SplitTest(unittest.TestCase):
    def test_stratified_60_40(self):
        cs = synthetic_cases({"literal": 50, "semantic": 17, "noise": 80, "owner": 1, "banglish": 7})
        m = split_mod.assign(cs)
        for tag in ("literal", "semantic", "noise", "owner", "banglish"):
            ids = [c["id"] for c in cs if c["primary_tag"] == tag]
            n_dev = sum(m[i] == "dev" for i in ids)
            self.assertLessEqual(abs(n_dev - 0.6 * len(ids)), 0.5, tag)
        self.assertEqual(set(m.values()), {"dev", "holdout"})

    def test_independent_of_file_order(self):
        cs = synthetic_cases({"a": 30, "b": 20})
        shuffled = cs[:]
        random.Random(7).shuffle(shuffled)
        self.assertEqual(split_mod.assign(cs), split_mod.assign(shuffled))

    def test_existing_assignments_are_stable_when_cases_grow(self):
        cs = synthetic_cases({"a": 30, "b": 20})
        first = split_mod.assign(cs)
        more = cs + synthetic_cases({"a": 10, "c": 5}, prefix="new")
        second = split_mod.assign(more, first)
        self.assertTrue(all(second[k] == v for k, v in first.items()))
        new_a = [c["id"] for c in more if c["primary_tag"] == "a"]
        self.assertLessEqual(abs(sum(second[i] == "dev" for i in new_a) - 0.6 * len(new_a)), 1.0)

    def test_dev_frac_bounds(self):
        with self.assertRaises(ValueError):
            split_mod.assign([], dev_frac=1.0)

    def test_cli_writes_ids_only_0600_and_keeps_old(self):
        with tempfile.TemporaryDirectory() as d:
            cases = Path(d) / "c.jsonl"
            rows = _rows(CASES_V2)
            cases.write_text("".join(json.dumps(r) + "\n" for r in rows[:20]), encoding="utf-8")
            r = subprocess.run([sys.executable, "-I", str(EVAL / "split.py"), "--cases", str(cases)],
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            sp = Path(d) / "c.split.json"
            self.assertEqual(stat.S_IMODE(sp.stat().st_mode), 0o600)
            text = sp.read_text(encoding="utf-8")
            assert_no_text(self, text + r.stdout + r.stderr)
            first = json.loads(text)["assign"]
            self.assertEqual(len(first), 20)
            chk = subprocess.run([sys.executable, "-I", str(EVAL / "split.py"), "--cases", str(cases), "--check"],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(chk.returncode, 0)
            cases.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            chk = subprocess.run([sys.executable, "-I", str(EVAL / "split.py"), "--cases", str(cases), "--check"],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(chk.returncode, 1)
            subprocess.run([sys.executable, "-I", str(EVAL / "split.py"), "--cases", str(cases)],
                           capture_output=True, text=True, timeout=60, check=True)
            second = json.loads(sp.read_text(encoding="utf-8"))["assign"]
            self.assertEqual(len(second), len(rows))
            self.assertTrue(all(second[k] == v for k, v in first.items()))

    def test_shipped_fixture_split_files_are_current(self):
        for c in (CASES_V1, CASES_V2):
            sp = split_mod.default_path(c)
            self.assertTrue(sp.is_file(), sp.name)
            cs = cases_mod.load_cases(c)
            self.assertEqual(split_mod.read_split(sp), split_mod.assign(cs), sp.name)


# ---------------------------------------------------------------------------------------------- statistics
def oc(tp=0, fp=0, fn=0, noise=False, silent=None):
    return {"tp": tp, "fp": fp, "fn": fn, "noise": noise, "silent": (tp + fp == 0) if silent is None else silent}


class StatsTest(unittest.TestCase):
    def sample(self):
        rng = random.Random(3)
        out = []
        for _ in range(60):
            if rng.random() < 0.5:
                out.append(oc(fp=int(rng.random() < 0.1), noise=True))
            else:
                hit = rng.random() < 0.7
                out.append(oc(tp=int(hit), fn=int(not hit), fp=int(rng.random() < 0.15)))
        return out

    def test_metrics(self):
        m = stats.metrics([oc(tp=2, fp=1, fn=1), oc(noise=True), oc(fp=1, noise=True)])
        self.assertAlmostEqual(m["precision"], 2 / 4)
        self.assertAlmostEqual(m["recall"], 2 / 3)
        self.assertAlmostEqual(m["silence"], 0.5)
        self.assertEqual((m["n"], m["noise"]), (3, 2))
        empty = stats.metrics([oc(noise=True)])
        self.assertIsNone(empty["precision"])
        self.assertIsNone(empty["recall"])

    def test_bootstrap_is_deterministic(self):
        s = self.sample()
        a = stats.bootstrap(s, 2000, 11)
        b = stats.bootstrap(s, 2000, 11)
        self.assertEqual(a, b)
        c = stats.bootstrap(s, 2000, 12)
        self.assertNotEqual(a, c)

    def test_bootstrap_brackets_point_estimate(self):
        s = self.sample()
        ci = stats.bootstrap(s)
        m = stats.metrics(s)
        for k in ("precision", "recall", "silence"):
            lo, hi = ci[k]
            self.assertLessEqual(lo, m[k])
            self.assertGreaterEqual(hi, m[k])
            self.assertLess(lo, hi)

    def test_bootstrap_degenerate(self):
        self.assertEqual(stats.bootstrap([]), {"precision": None, "recall": None, "silence": None})
        perfect = [oc(tp=1)] * 5 + [oc(noise=True)] * 5
        ci = stats.bootstrap(perfect, 500, 1)
        self.assertEqual(ci["precision"], [1.0, 1.0])
        self.assertEqual(ci["silence"], [1.0, 1.0])
        self.assertIsNone(stats.bootstrap([oc(noise=True)], 100, 1)["precision"])

    def test_quantile(self):
        self.assertEqual(stats._quantile([1.0, 2.0, 3.0, 4.0, 5.0], 0.5), 3.0)
        self.assertAlmostEqual(stats._quantile([0.0, 10.0], 0.25), 2.5)
        self.assertEqual(stats._quantile([7.0], 0.9), 7.0)

    def test_sign_test_values(self):
        self.assertEqual(stats.sign_test(0, 0), 1.0)
        self.assertEqual(stats.sign_test(1, 0), 1.0)
        self.assertEqual(stats.sign_test(5, 5), 1.0)
        self.assertAlmostEqual(stats.sign_test(10, 0), 2 / 1024)
        self.assertAlmostEqual(stats.sign_test(0, 10), 2 / 1024)
        self.assertAlmostEqual(stats.sign_test(8, 2), 112 / 1024)
        self.assertAlmostEqual(stats.sign_test(15, 5), 2 * 21700 / 2 ** 20)
        self.assertAlmostEqual(stats.sign_test(6, 0), 0.03125)
        self.assertAlmostEqual(stats.sign_test(4, 6), stats.sign_test(6, 4))


# ---------------------------------------------------------------------------------------------- compare
def result(cases: dict) -> dict:
    return {cid: {"id": cid, "tags": tags, "split": "dev", "note_hit": nh,
                  "outcome": {"combined": o, "literal": o}} for cid, (tags, o, nh) in cases.items()}


class CompareTest(unittest.TestCase):
    def test_wins_losses_ties_by_tag(self):
        a = result({"1": (["x"], oc(fn=1), None), "2": (["x"], oc(tp=1), None), "3": (["y"], oc(fp=1, noise=True), True),
                    "4": (["y"], oc(noise=True), False), "5": (["x", "y"], oc(tp=1, fp=1), None),
                    "only_a": (["x"], oc(), None)})
        b = result({"1": (["x"], oc(tp=1), None), "2": (["x"], oc(tp=1), None), "3": (["y"], oc(noise=True), True),
                    "4": (["y"], oc(fp=2, noise=True), True), "5": (["x", "y"], oc(tp=1), None),
                    "only_b": (["y"], oc(), None)})
        r = compare_mod.compare(a, b)
        self.assertEqual((r["paired"], r["only_a"], r["only_b"]), (5, 1, 1))
        self.assertEqual(r["by_tag"]["(all)"], {"wins": 3, "losses": 1, "ties": 1, "p_value": 0.625})
        self.assertEqual(r["by_tag"]["x"], {"wins": 2, "losses": 0, "ties": 1, "p_value": 0.5})
        self.assertEqual(r["by_tag"]["y"]["wins"], 2)
        self.assertEqual(r["by_tag"]["y"]["losses"], 1)
        self.assertEqual(r["won_ids"], ["1", "3", "5"])
        self.assertEqual(r["lost_ids"], ["4"])
        n = compare_mod.compare(a, b, metric="note")
        self.assertEqual((n["by_tag"]["(all)"]["wins"], n["by_tag"]["(all)"]["ties"]), (1, 1))
        fp = compare_mod.compare(a, b, metric="fp")
        self.assertEqual(fp["by_tag"]["(all)"]["losses"], 1)

    def test_rejects_v1_results(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "old.json"
            p.write_text(json.dumps({"cases": [{"idx": 0, "expected": []}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                compare_mod.load_result(p)

    def test_end_to_end_two_runs(self):
        with tempfile.TemporaryDirectory() as d:
            ja, jb, jc = Path(d) / "a.json", Path(d) / "b.json", Path(d) / "c.json"
            run_eval("--quiet", "--no-semantic", "--json", str(ja), "--split", "all")
            run_eval("--stub-embedder", "--quiet", "--cutoff", "0.5", "--margin", "0.05", "--json", str(jb),
                     "--split", "all")
            r = subprocess.run([sys.executable, "-I", str(EVAL / "compare.py"), str(ja), str(jb), "--list",
                                "--json", str(jc)], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            assert_no_text(self, r.stdout + r.stderr + jc.read_text(encoding="utf-8"))
            res = json.loads(jc.read_text(encoding="utf-8"))
            self.assertEqual(res["paired"], len(_rows(CASES_V2)))
            self.assertGreaterEqual(res["by_tag"]["(all)"]["wins"], 1)
            self.assertEqual(res["by_tag"]["(all)"]["losses"], 0)
            self.assertIn("sign test p", r.stdout)


# ---------------------------------------------------------------------------------------------- note adapter
class AdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from plugin import provider
        from plugin.index import GraphIndex
        cls.prov = provider
        idx = GraphIndex(GRAPH)
        idx.refresh()
        cls.nodes = idx.snapshot()
        cls.cfg = dict(provider.DEFAULTS)

    def test_available(self):
        self.assertTrue(adapter.available(self.prov))
        self.assertFalse(adapter.available(object()))

    def test_hit_miss_and_budget(self):
        f = adapter.note_hit
        self.assertTrue(f(self.prov, self.nodes, ["Sam Ortiz"], ["Sam Ortiz"], "KINDERGARTEN", self.cfg))
        self.assertFalse(f(self.prov, self.nodes, ["Sam Ortiz"], ["Sam Ortiz"], "zeppelin", self.cfg))
        self.assertFalse(f(self.prov, self.nodes, [], ["Sam Ortiz"], "kindergarten", self.cfg))
        # the substring must be in the expected node's own line, not another node's
        self.assertFalse(f(self.prov, self.nodes, ["Sam Ortiz", "Meera Das"], ["Meera Das"], "kindergarten",
                           self.cfg))
        self.assertIsNone(f(self.prov, self.nodes, ["Sam Ortiz"], ["Sam Ortiz"], None, self.cfg))
        # a note cut off by the per-node cap is not counted
        tiny = dict(self.cfg, max_chars_per_node=40)
        self.assertFalse(f(self.prov, self.nodes, ["Sam Ortiz"], ["Sam Ortiz"], "fintech", tiny))


# ---------------------------------------------------------------------------------------------- run_eval v2
class RunEvalV2Test(unittest.TestCase):
    def test_sweep_refused_outside_dev(self):
        for sp in ("holdout", "all"):
            r = run_eval("--stub-embedder", "--sweep", "--split", sp, ok=False)
            self.assertEqual(r.returncode, 2)
            self.assertIn("--sweep is allowed only with --split dev", r.stderr)

    def test_holdout_banner(self):
        r = run_eval("--no-semantic", "--quiet", "--split", "holdout")
        self.assertIn("HOLDOUT: do not tune on this", r.stdout)
        r = run_eval("--no-semantic", "--quiet")
        self.assertNotIn("HOLDOUT", r.stdout)

    def test_splits_partition_and_match_sidecar(self):
        with tempfile.TemporaryDirectory() as d:
            got = {}
            for sp in ("dev", "holdout", "all"):
                j = Path(d) / f"{sp}.json"
                run_eval("--no-semantic", "--quiet", "--split", sp, "--json", str(j))
                got[sp] = json.loads(j.read_text(encoding="utf-8"))
            dev = {c["id"] for c in got["dev"]["cases"]}
            hold = {c["id"] for c in got["holdout"]["cases"]}
            self.assertFalse(dev & hold)
            self.assertEqual(dev | hold, {c["id"] for c in got["all"]["cases"]})
            side = split_mod.read_split(split_mod.default_path(CASES_V2))
            self.assertTrue(all(side[i] == "dev" for i in dev) and all(side[i] == "holdout" for i in hold))
            gap = got["all"]["gap"]
            bs = got["all"]["by_split"]
            self.assertAlmostEqual(gap["recall"], round(bs["dev"]["recall"] - bs["holdout"]["recall"], 3))
            self.assertIsNone(got["dev"]["gap"])

    def test_full_report_has_no_text(self):
        with tempfile.TemporaryDirectory() as d:
            j = Path(d) / "o.json"
            r = run_eval("--stub-embedder", "--split", "all", "--cutoff", "0.5", "--margin", "0.05", "--json", str(j))
            out = r.stdout + r.stderr
            for marker in ("# bootstrap 95% intervals", "# per tag", "# note-level", "# by split", "(dev minus holdout)"):
                self.assertIn(marker, out)
            assert_no_text(self, out)
            data = j.read_text(encoding="utf-8")
            assert_no_text(self, data)
            d2 = json.loads(data)
            self.assertEqual(d2["format"], "sarathi-eval-v2")
            self.assertEqual(set(d2["by_tag"]["(all)"]["ci"]), {"precision", "recall", "silence"})
            by_id = {c["id"]: c for c in d2["cases"]}
            self.assertIs(by_id["v2-001"]["note_hit"], True)
            priya = [c for c in d2["cases"] if c["expected"] == ["Priya Nair"]][0]
            self.assertIs(priya["note_hit"], False)
            self.assertEqual(d2["note"]["cases"], len(NOTES))
            o = by_id["v2-001"]["outcome"]["combined"]
            self.assertEqual((o["tp"], o["fp"], o["fn"]), (1, 0, 0))

    def test_bootstrap_output_is_reproducible(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.json", Path(d) / "b.json"
            run_eval("--stub-embedder", "--quiet", "--json", str(a))
            run_eval("--stub-embedder", "--quiet", "--json", str(b))
            ja, jb = json.loads(a.read_text()), json.loads(b.read_text())
            self.assertEqual(ja["ci"], jb["ci"])
            self.assertEqual(ja["by_tag"], jb["by_tag"])
            self.assertEqual(ja["bootstrap"], {"n": 2000, "seed": stats.BOOT_SEED, "level": 0.95})

    def test_v1_cases_without_split_file(self):
        with tempfile.TemporaryDirectory() as d:
            j = Path(d) / "o.json"
            r = run_eval("--no-semantic", "--quiet", "--split", "all", "--split-file", str(Path(d) / "none.json"),
                         "--json", str(j), cases=CASES_V1)
            self.assertIn(f"placed_in_memory={len(_rows(CASES_V1))}", r.stdout)
            assert_no_text(self, r.stdout)
            self.assertFalse((Path(d) / "none.json").exists())  # run_eval never writes the split
            self.assertEqual(len(json.loads(j.read_text())["cases"]), len(_rows(CASES_V1)))

    def test_tag_filter_with_tags_list(self):
        with tempfile.TemporaryDirectory() as d:
            j = Path(d) / "o.json"
            run_eval("--no-semantic", "--quiet", "--split", "all", "--tag", "person", "--json", str(j))
            cs = json.loads(j.read_text())["cases"]
            self.assertTrue(cs and all("person" in c["tags"] for c in cs))


# ---------------------------------------------------------------------------------------------- label.py
class LabelTest(unittest.TestCase):
    MSGS = ["lunch with Sammy at the orchard cafe", "the dishwasher is beeping", "unsure about this one",
            "lunch with Sammy at the orchard cafe"]

    def scripted(self, answers):
        it = iter(answers)
        return lambda prompt: next(it)

    def test_label_flow_modes_and_resume(self):
        names = label_mod.graph_names(GRAPH)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "cases.jsonl"
            show = io.StringIO()
            answers = ["maybe", "y", "", "Nobody Known", "sammy, Sam Ortiz", "literal, person",
                       "n", "",
                       "s",
                       "q"]
            counts = label_mod.label(self.MSGS, out, names=names, ask=self.scripted(answers), show=show)
            self.assertEqual((counts["yes"], counts["no"], counts["skip"], counts["left"]), (1, 1, 1, 1))
            self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)
            skipped = out.with_name(out.name + ".skipped")
            self.assertEqual(stat.S_IMODE(skipped.stat().st_mode), 0o600)
            rows = _rows(out)
            self.assertEqual(rows[0]["expected"], ["Sam Ortiz"])
            self.assertEqual((rows[0]["tag"], rows[0]["tags"]), ("literal", ["literal", "person"]))
            self.assertEqual((rows[1]["expected"], rows[1]["tag"]), ([], "noise"))
            self.assertNotIn("orchard", skipped.read_text())
            self.assertIn("not in the graph", show.getvalue())
            # the written file is a valid cases file
            cs = cases_mod.load_cases(out)
            self.assertEqual([c["id"] for c in cs], [cases_mod.derive_id(self.MSGS[0]), cases_mod.derive_id(self.MSGS[1])])
            # resume: only the duplicate (id ~2) is left
            show2 = io.StringIO()
            counts = label_mod.label(self.MSGS, out, names=names, ask=self.scripted(["n", "noise,dup"]), show=show2)
            self.assertEqual((counts["already"], counts["no"]), (3, 1))
            self.assertIn("[1/1]", show2.getvalue())
            self.assertTrue(_rows(out)[-1]["id"].endswith("~2"))

    def test_existing_output_is_tightened_to_0600(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "cases.jsonl"
            out.write_text("", encoding="utf-8")
            os.chmod(out, 0o644)
            label_mod.label(self.MSGS[1:2], out, ask=self.scripted(["n", ""]), show=io.StringIO())
            self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)

    def test_cli_refuses_non_tty(self):
        with tempfile.TemporaryDirectory() as d:
            cap = Path(d) / "cap.jsonl"
            cap.write_text(json.dumps({"message": "the orchard secret plan"}) + "\n", encoding="utf-8")
            r = subprocess.run([sys.executable, "-I", str(EVAL / "label.py"), "--capture", str(cap), "--out",
                                str(Path(d) / "o.jsonl")], capture_output=True, text=True, input="y\n", timeout=60)
            self.assertEqual(r.returncode, 2)
            self.assertNotIn("orchard", r.stdout + r.stderr)
            self.assertFalse((Path(d) / "o.jsonl").exists())

    def test_bad_capture_errors_are_textless(self):
        with tempfile.TemporaryDirectory() as d:
            cap = Path(d) / "cap.jsonl"
            cap.write_text('{"message": 5, "note": "orchard"}\n', encoding="utf-8")
            with self.assertRaises(ValueError) as cm:
                label_mod.read_capture(cap)
            self.assertNotIn("orchard", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
