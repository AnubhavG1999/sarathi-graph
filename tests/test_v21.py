"""v2.1 staged pipeline: note-level selection, two-band admission, neighbour expansion, session focus, Banglish
handling, eval hooks and log hygiene. Synthetic data only; the stub embedder is a bag of words, so similarities
here are exact and small, which is why cutoffs in these tests are lower than production values."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest

from conftest import OWNER_KW, ROOT, StubEmbedder, EmbedError, make_provider, read_log, wait_vectors, write_graph
from plugin import recall, semantic
from plugin.banglish import (gloss_query, load_gloss, parse_gloss, skeleton, split_glued_suffixes, STARTER_GLOSS,
                             transliterate)
from plugin.index import _parse
from plugin.literal import LiteralMatcher
from plugin.provider import DEFAULTS, SarathiGraphProvider, _coerce
from plugin.semantic import SemHit, SemanticIndex, node_chunks_indexed, select_semantic
from stub_embedder import vector

NIKHIL_NOTES = json.loads((ROOT / "eval" / "fixtures" / "graph_v21.json").read_text(encoding="utf-8"))[
    "nodes"]["Nikhil Rao"]["notes"]
G21 = {"nodes": {
    "Arjun Mehta": {"type": "person", "aliases": ["Arjun"], "notes": ["2026-01-01: owner"]},
    "Sam Ortiz": {"type": "person", "aliases": ["Sammy"], "notes": ["2026-01-01: climbing sundays gym",
                                                                   "2026-02-01: fintech backend engineer"]},
    "Climbing": {"type": "interest", "notes": ["2026-01-01: bouldering grade v3",
                                               "2026-02-01: want v5 boulder summer"]},
    "Pottery Studio": {"type": "project", "notes": ["2026-03-01: kiln glaze pottery wheel tuesday"]},
    "Hiking": {"type": "interest", "notes": ["2026-01-01: mountain trails weekends"]},
    "Nikhil Rao": {"type": "person", "notes": NIKHIL_NOTES},
}, "edges": [{"a": "Sam Ortiz", "rel": "does", "b": "Climbing"}]}
ALLERGY_Q = "Nikhil Rao allergic peanuts cashews"
CAT_Q = "Nikhil Rao rescue cat biscuit shelter"
NEIGHBOUR_Q = "Sammy boulder grade V5 now"
POTTERY_Q = "kiln glaze pottery tonight maybe"  # stub cosine 0.548 with the Pottery Studio note


def sim(a: str, b: str) -> float:
    return sum(x * y for x, y in zip(vector(a), vector(b)))


@pytest.fixture
def g21(tmp_path):
    return write_graph(tmp_path / "g21.json", json.loads(json.dumps(G21)))


def ready(tmp_path, graph, stub, **cfg):
    p, home = make_provider(tmp_path, graph, stub, **cfg)
    wait_vectors(p)
    return p, home


def last(home, event=None):
    evs = [e for e in read_log(home) if event is None or e["event"] == event]
    return evs[-1] if evs else None


# ================================================================ config
def test_v21_defaults_are_off():
    assert (DEFAULTS["note_level"], DEFAULTS["semantic_confirm_cutoff"], DEFAULTS["margin_graph_aware"],
            DEFAULTS["neighbour_expansion"], DEFAULTS["session_focus"], DEFAULTS["query_concat_previous"],
            DEFAULTS["banglish_skeleton"], DEFAULTS["gloss_file"]) == (False, 0.0, False, False, False, False,
                                                                       False, "")
    keys = {f["key"] for f in SarathiGraphProvider().get_config_schema()}
    assert {"note_level", "semantic_confirm_cutoff", "margin_graph_aware", "neighbour_expansion", "session_focus",
            "query_concat_previous", "banglish_skeleton", "gloss_file"} <= keys


@pytest.mark.parametrize("raw, want", [(0, 0.0), (-1, 0.0), (0.3, 0.5), (0.62, 0.62), (2, 0.99), ("0.65", 0.65)])
def test_confirm_cutoff_coerced(raw, want):
    assert _coerce({"semantic_confirm_cutoff": raw}) == {"semantic_confirm_cutoff": want}


def test_v21_coerce_tolerant():
    out = _coerce({"note_level": "yes", "session_focus": "off", "semantic_confirm_cutoff": "x", "gloss_file": 5,
                   "banglish_skeleton": 1})
    assert out == {"note_level": True, "session_focus": False, "banglish_skeleton": True}
    assert _coerce({"gloss_file": " ~/g.txt "}) == {"gloss_file": "~/g.txt"}


# ================================================================ A. note-level selection
def test_chunks_indexed_all_notes_and_rank_chunks(tmp_path, stub):
    nodes = _parse(json.loads(json.dumps(G21)))
    ch = node_chunks_indexed(nodes["Nikhil Rao"], 0)
    assert [i for _, i in ch] == [semantic.CARD] + list(range(15))
    assert [i for _, i in node_chunks_indexed(nodes["Nikhil Rao"], 12)][1] == 3  # 2.0: last 12 only
    sem = SemanticIndex(stub, tmp_path / "c.json", max_notes=0)
    sem.sync(nodes, "k")
    assert sem.wait(10)
    hit = [h for h in sem.rank(vector(CAT_Q)) if h.node == "Nikhil Rao"][0]
    assert hit.chunks[0][0] == 8 and hit.chunks[0][1] == hit.sim  # the Biscuit note, best first
    assert SemHit("Nikhil Rao", hit.sim) == hit  # chunks are not part of equality


def test_note_level_brings_old_note(tmp_path, g21, stub):
    p, _ = make_provider(tmp_path, g21, stub)
    wait_vectors(p)
    assert "peanuts" not in p.prefetch(ALLERGY_Q, session_id="s1")  # 2.0: oldest note never fits
    q, home = make_provider(tmp_path, g21, stub, note_level=True)
    wait_vectors(q)
    out = q.prefetch(ALLERGY_Q, session_id="s1")
    line = out.split("\n")[1]
    assert line.startswith("- Nikhil Rao (person): 2025-01-05: Allergic to peanuts")  # matched note first
    assert len(line) <= 600 and not line.endswith("…")  # whole notes only
    ev = last(home, "recall")
    assert ev["notes"][0][0] == 0 and all(isinstance(i, int) for i in ev["notes"][0])


def test_note_level_dedup_is_per_note(tmp_path, g21, stub):
    p, _ = ready(tmp_path, g21, stub, note_level=True, max_chars_per_node=160)
    first = p.prefetch(ALLERGY_Q, session_id="s1")
    assert "peanuts" in first and "Biscuit" not in first
    assert p.prefetch(ALLERGY_Q + " again", session_id="s1") == ""  # the matched note was already injected
    again = p.prefetch(CAT_Q, session_id="s1")  # same node, a different matched note
    assert "Biscuit" in again and "peanuts" not in again
    assert again.count("2025-") == 1  # re-injection shows only the new matched note, no filler
    # 2.0 rule for comparison: once per session per node
    q, _ = ready(tmp_path, g21, stub)
    assert q.prefetch(ALLERGY_Q, session_id="s1") and q.prefetch(CAT_Q, session_id="s1") == ""


def test_note_level_reset_clears_note_set(tmp_path, g21, stub):
    p, _ = ready(tmp_path, g21, stub, note_level=True)
    assert p.prefetch(ALLERGY_Q, session_id="s1")
    p.on_session_switch("s1", parent_session_id="s1", reset=True)
    assert p._sessions["s1"].injected_notes == set()
    assert "peanuts" in p.prefetch(ALLERGY_Q, session_id="s1")


def test_line_notes_whole_notes_and_cap():
    n = _parse({"nodes": {"X": {"type": "t", "notes": ["2026-01-01: aaaa", "2026-02-01: bbbb", "2026-03-01: cccc"]},
                          "Z": {"type": "t"}}, "edges": [{"a": "X", "rel": "r", "b": "Z"}]})["X"]
    line, chosen = recall.line_notes(n, [0], [2, 1], cap=60)
    assert chosen == [0, 2] and line == "- X (t): 2026-01-01: aaaa; 2026-03-01: cccc | X r Z"
    line, chosen = recall.line_notes(n, [], [2, 1, 0], cap=600)
    assert line == recall.line_v20(n, 600)  # no matched notes and room for all: same as 2.0


# ================================================================ B. two-band admission
def H(*pairs):
    return [SemHit(n, s) for n, s in pairs]


def test_select_default_has_no_v21_diag():
    _, diag = select_semantic(H(("A", .8), ("B", .5)), exclude=set(), cutoff=.7, margin=.04, top_k=1)
    assert set(diag) == {"top", "margin"}


def test_confirm_band_needs_rare_term():
    r = H(("A", .65), ("B", .5))
    hits, diag = select_semantic(r, exclude=set(), cutoff=.7, margin=.04, top_k=1, confirm_cutoff=.6,
                                 rare=lambda n: n == "A")
    assert [h.node for h in hits] == ["A"] and diag["admit"] == [["A", "confirm"]]
    hits, diag = select_semantic(r, exclude=set(), cutoff=.7, margin=.04, top_k=1, confirm_cutoff=.6,
                                 rare=lambda n: False)
    assert hits == [] and diag["stop"] == "no_rare_term"


def test_lexical_overlap_alone_never_admits():
    hits, diag = select_semantic(H(("A", .55), ("B", .1)), exclude=set(), cutoff=.7, margin=.04, top_k=1,
                                 confirm_cutoff=.6, rare=lambda n: True)
    assert hits == [] and diag["stop"] == "below_cutoff"


def test_confirm_at_or_above_cutoff_is_off():
    r = H(("A", .65), ("B", .5))
    assert select_semantic(r, exclude=set(), cutoff=.6, margin=.04, top_k=1, confirm_cutoff=.6,
                           rare=lambda n: True) == select_semantic(r, exclude=set(), cutoff=.6, margin=.04, top_k=1)


def test_graph_aware_margin_treats_neighbours_as_cluster():
    r = H(("A", .80), ("B", .79), ("C", .60))
    nb = {"A": {"B"}, "B": {"A"}}.get
    plain, _ = select_semantic(r, exclude=set(), cutoff=.7, margin=.04, top_k=2)
    assert plain == []  # 2.0: the neighbour runner-up cancels the top node
    hits, diag = select_semantic(r, exclude=set(), cutoff=.7, margin=.04, top_k=2, nbrs=lambda n: nb(n, ()),
                                 graph_aware=True)
    assert [h.node for h in hits] == ["A", "B"] and diag["admit"] == [["A", "strong"], ["B", "strong"]]
    hits, _ = select_semantic(H(("A", .80), ("C", .79)), exclude=set(), cutoff=.7, margin=.04, top_k=2,
                              nbrs=lambda n: nb(n, ()), graph_aware=True)
    assert hits == []  # a close NON-neighbour still blocks


def test_graph_aux_rare_terms():
    nodes = _parse(json.loads(json.dumps(G21)))
    aux = recall.graph_aux(nodes, "test-key")
    assert aux.rare_max_df == 2  # max(2, 10% of 6 nodes)
    assert "kiln" in aux.rare_terms(["kiln", "nonexistent"]) and "nonexistent" not in aux.rare_terms(["nonexistent"])
    assert "climb" not in aux.rare_terms(["2026"])  # dates are in every node


def test_provider_confirm_band(tmp_path, g21, stub):
    s = sim(POTTERY_Q, "Pottery Studio: kiln glaze pottery wheel tuesday")
    assert 0.53 < s < 0.6
    p, home = ready(tmp_path, g21, stub, semantic_cutoff=0.6)
    assert p.prefetch(POTTERY_Q, session_id="s1") == ""  # 2.0 band only
    p, home = ready(tmp_path, g21, stub, semantic_cutoff=0.6, semantic_confirm_cutoff=0.5)
    assert "- Pottery Studio" in p.prefetch(POTTERY_Q, session_id="s1")
    ev = last(home, "recall")
    assert ev["semantic"]["admit"] == [["Pottery Studio", "confirm"]] and ev["results"][0][2] == "semantic"
    p, home = ready(tmp_path, g21, stub, semantic_cutoff=0.6, semantic_confirm_cutoff=0.56)
    assert p.prefetch(POTTERY_Q, session_id="s1") == ""  # rare term present, similarity below the band
    assert last(home)["semantic"]["stop"] == "below_cutoff"


def test_rank_ms_logged(tmp_path, g21, stub):
    p, home = ready(tmp_path, g21, stub)
    p.prefetch(POTTERY_Q, session_id="s1")
    sem = last(home)["semantic"]
    assert sem["status"] == "ok" and isinstance(sem["rank_ms"], float) and sem["rank_ms"] >= 0


# ================================================================ C. neighbours and session focus
def test_neighbour_expansion(tmp_path, g21, stub):
    p, home = ready(tmp_path, g21, stub)
    out = p.prefetch(NEIGHBOUR_Q, session_id="s1")
    assert "- Sam Ortiz" in out and "Climbing" not in out.split("\n")[-1].split(" | ")[0]
    assert last(home, "recall")["semantic"] == {"status": "literal_hit"}
    p, home = ready(tmp_path, g21, stub, neighbour_expansion=True)
    out = p.prefetch(NEIGHBOUR_Q, session_id="s1")
    ev = last(home, "recall")
    assert [r[0] for r in ev["results"]] == ["Sam Ortiz", "Climbing"]
    assert [r[2] for r in ev["results"]] == ["literal", "neighbour"] and ev["semantic"]["scope"] == "neighbour"


def test_neighbour_expansion_scoped_and_at_most_one(tmp_path, g21, stub):
    p, home = ready(tmp_path, g21, stub, neighbour_expansion=True, semantic_top_k=3)
    out = p.prefetch("Sammy kiln glaze pottery wheel tuesday", session_id="s1")  # Pottery is not a neighbour
    assert "Pottery" not in out and [r[0] for r in last(home, "recall")["results"]] == ["Sam Ortiz"]
    g = json.loads(g21.read_text())
    g["nodes"]["Pinecrest"] = {"type": "place", "notes": ["2026-01-01: boulder grade v5 gym"]}
    g["edges"].append({"a": "Sam Ortiz", "rel": "member of", "b": "Pinecrest"})
    write_graph(g21, g)
    os.utime(g21, ns=(time.time_ns(), time.time_ns() + 10_000_000))
    p, home = ready(tmp_path, g21, stub, neighbour_expansion=True, semantic_top_k=3, semantic_margin=0.0)
    p.prefetch("Sammy " + NEIGHBOUR_Q, session_id="s1")
    assert sum(1 for r in last(home, "recall")["results"] if r[2] == "neighbour") == 1


def test_session_focus_pronoun_scope(tmp_path, g21, stub):
    # without focus, a pronoun message searches every node
    p, _ = ready(tmp_path, g21, stub)
    assert "Pottery" in p.prefetch("is he doing kiln glaze pottery wheel", session_id="s1")
    # with focus, it searches only the focus nodes and their neighbours
    p, home = ready(tmp_path, g21, stub, session_focus=True)
    assert "Sam Ortiz" in p.prefetch("Sammy called", session_id="s1")
    assert p._sessions["s1"].focus == ["Sam Ortiz"]
    assert p.prefetch("is he doing kiln glaze pottery wheel", session_id="s1") == ""
    assert last(home)["semantic"]["scope"] == "focus"
    out = p.prefetch("what grade is he at", session_id="s1")
    ev = last(home, "recall")
    assert "- Climbing" in out and ev["results"][0][2] == "focus"
    assert p._sessions["s1"].focus == ["Sam Ortiz", "Climbing"]


def test_session_focus_short_message(tmp_path, g21, stub):
    p, home = ready(tmp_path, g21, stub)
    p.prefetch("Sammy called", session_id="s1")
    assert p.prefetch("grade v3?", session_id="s1") == "" and last(home)["semantic"]["status"] == "short"
    p, home = ready(tmp_path, g21, stub, session_focus=True)
    p.prefetch("Sammy called", session_id="s1")
    assert "- Climbing" in p.prefetch("grade v3?", session_id="s1")


def test_focus_keeps_last_three(tmp_path, g21, stub):
    p, _ = ready(tmp_path, g21, stub, session_focus=True, layers="literal")
    for name in ("Sammy", "Hiking", "Climbing", "Nikhil Rao"):
        p.prefetch(f"{name} news today", session_id="s1")
    assert p._sessions["s1"].focus == ["Hiking", "Climbing", "Nikhil Rao"]


def test_focus_cleared_when_gate_closes(tmp_path, g21, stub):
    p, _ = ready(tmp_path, g21, stub, session_focus=True, query_concat_previous=True)
    p.prefetch("Sammy called about sunday", session_id="s1")
    st = p._sessions["s1"]
    assert st.focus == ["Sam Ortiz"] and st.prev_query
    p.on_turn_start(2, "hello", session_id="s1", author_id="15550000000")  # a non-owner author closes the gate
    assert st.allowed is False and st.focus == [] and st.prev_query == ""
    assert p.prefetch("what grade is he at", session_id="s1") == ""


def test_focus_cleared_on_config_reload_close_and_reset(tmp_path, g21, stub):
    p, home = ready(tmp_path, g21, stub, session_focus=True)
    p.prefetch("Sammy called", session_id="s1")
    p.on_session_switch("s1", parent_session_id="s1", reset=True)
    assert p._sessions["s1"].focus == []
    p.prefetch("Sammy called", session_id="s1")
    conf = json.loads((home / "sarathi-graph.json").read_text())
    conf["owner_ids"] = ["15550000000"]
    (home / "sarathi-graph.json").write_text(json.dumps(conf))
    os.utime(home / "sarathi-graph.json", ns=(time.time_ns(), time.time_ns() + 10_000_000))
    assert p.prefetch("what grade is he at", session_id="s1") == ""
    assert p._sessions["s1"].allowed is False and p._sessions["s1"].focus == []


def test_focus_not_inherited_by_new_session(tmp_path, g21, stub):
    p, _ = ready(tmp_path, g21, stub, session_focus=True)
    p.prefetch("Sammy called", session_id="s1")
    p.on_session_switch("s2", parent_session_id="s1")
    assert p._sessions["s2"].focus == []


def test_query_concat_previous(tmp_path, g21, stub):
    p, home = ready(tmp_path, g21, stub, semantic_cutoff=0.6)
    p.prefetch(POTTERY_Q, session_id="s1")
    assert p.prefetch("wheel class?", session_id="s1") == "" and last(home)["semantic"]["status"] == "short"
    assert p._sessions["s1"].prev_query == ""  # not kept when the key is off
    p, home = ready(tmp_path, g21, stub, semantic_cutoff=0.6, query_concat_previous=True)
    assert p.prefetch(POTTERY_Q, session_id="s1") == ""
    assert "- Pottery Studio" in p.prefetch("wheel class?", session_id="s1")
    assert last(home, "recall")["semantic"]["concat"] is True


# ================================================================ D. Banglish
@pytest.mark.parametrize("a, b", [("Sourav", "Saurabh"), ("Sourav", "সৌরভ"), ("Debashish", "Debasis"),
                                  ("Kolkata", "Kolkatta"), ("Rajib", "Rajeev"), ("राहुल", "Rahul")])
def test_skeleton_folds_variants(a, b):
    assert skeleton(a) == skeleton(b)


def test_skeleton_keeps_different_names_apart():
    assert skeleton("Sourav") != skeleton("Gaurav") and skeleton("Priya") != skeleton("Piya")
    assert transliterate("সৌরভ") == "sourabh"


SK = {"nodes": {
    "Arjun Mehta": {"type": "person", "aliases": ["Arjun"]},
    "Sourav Pal": {"type": "person", "aliases": ["Sourav"]},
    "Debashish Roy": {"type": "person"},
    "Rajib Sen": {"type": "person"}, "Rajeev Sen": {"type": "person"},
    "Priya Nair": {"type": "person"}, "Kolkata": {"type": "place", "aliases": ["Calcutta"]},
    "Ravi Kumar": {"type": "person"},
}, "edges": []}


def M(**kw):
    return LiteralMatcher(_parse(json.loads(json.dumps(SK))), owner_node="Arjun Mehta", **kw)


def names(m, text):
    return [h.node for h in m.match(text)]


def test_skeleton_off_by_default():
    assert names(M(), "Saurabh-er sathe dekha") == []
    assert names(M(skeleton=True), "Saurabh-er sathe dekha") == ["Sourav Pal"]


def test_skeleton_matches_variants_and_script():
    m = M(skeleton=True)
    assert names(m, "Debasis ke phone kor") == ["Debashish Roy"]
    assert names(m, "Kolkatta jabo") == ["Kolkata"]
    assert names(m, "সৌরভ আসছে") == ["Sourav Pal"]
    assert [h.via for h in m.match("Saurabh asche, Kolkata jabo")] == ["skeleton", "exact"]


def test_skeleton_ambiguity_rule():
    m = M(skeleton=True)
    assert names(m, "Rajiv er dokan") == []  # Rajib and Rajeev share a skeleton: neither fires
    assert m.skel_ambiguous >= 1
    assert names(m, "Rajib er dokan") == ["Rajib Sen"]  # exact spelling still works


def test_skeleton_min_length():
    m = M(skeleton=True)
    assert names(m, "Rabi kothay") == []  # "Ravi" is shorter than 5: no skeleton phrase
    assert names(m, "Ravi kothay") == ["Ravi Kumar"]


def test_skeleton_owner_never_fires():
    m = LiteralMatcher(_parse({"nodes": {"Sourav Pal": {"type": "person", "aliases": ["Sourav"]},
                                         "Saurabh Das": {"type": "person"}}, "edges": []}),
                       owner_node="Sourav Pal", skeleton=True)
    assert names(m, "Sourab here") == []  # both skeletons collide: ambiguous, so nothing


def test_glued_suffix_split():
    m = M(skeleton=True)
    assert names(M(), "Priyaʼr sathe kotha") == []  # U+02BC is a letter to the tokenizer: one token
    assert names(m, "Priyaʼr sathe kotha") == ["Priya Nair"]
    assert names(m, "Priya-r sathe, Sourav'ke bolo") == ["Priya Nair", "Sourav Pal"]  # already split by 2.0
    assert split_glued_suffixes("donʼt", lambda t: True) == "donʼt"  # "t" is not a case suffix
    assert split_glued_suffixes("Priyaʼr", lambda t: False) == "Priyaʼr"  # not a known name
    s = "Priyaʼr sathe"
    assert len(split_glued_suffixes(s, lambda t: t == "priya")) == len(s)


def test_gloss_parse_and_query():
    lex = parse_gloss("# c\nboudi = sister-in-law\nbari\thome house\nbad line\ntwo words = x\nBARI = home\n")
    assert lex == {"boudi": "sister-in-law", "bari": "home"}
    assert gloss_query("boudi r bari", lex) == "boudi r bari sister-in-law home"
    assert gloss_query("nothing here", lex) == "nothing here"
    assert len(gloss_query("boudi " * 300, lex)) <= 1000


def test_starter_gloss_shape():
    lex, ok = load_gloss(str(STARTER_GLOSS))
    assert ok and 55 <= len(lex) <= 80
    assert {"boudi", "didi", "mama", "kaku", "bondhu", "bari", "kaj", "biye"} <= set(lex)


def test_gloss_reload_and_missing(tmp_path):
    f = tmp_path / "g.txt"
    f.write_text("bari = home\n", encoding="utf-8")
    assert load_gloss(str(f)) == ({"bari": "home"}, True)
    f.write_text("bari = house\nkaj = work\n", encoding="utf-8")
    os.utime(f, ns=(time.time_ns(), time.time_ns() + 10_000_000))
    assert load_gloss(str(f))[0] == {"bari": "house", "kaj": "work"}
    assert load_gloss(str(tmp_path / "missing.txt")) == ({}, False)


def test_provider_gloss(tmp_path, stub):
    g = write_graph(tmp_path / "gl.json", {"nodes": {
        "Arjun Mehta": {"type": "person", "aliases": ["Arjun"]},
        "Priya Nair": {"type": "person", "notes": ["2026-01-01: sister law birthday march"]},
        "Hiking": {"type": "interest", "notes": ["2026-01-01: mountain trails weekends"]}}, "edges": []})
    gl = tmp_path / "home-gloss.txt"
    gl.write_text("boudi = sister law\n", encoding="utf-8")
    p, _ = ready(tmp_path, g, stub)
    assert p.prefetch("boudi r birthday kobe re", session_id="s1") == ""
    p, home = ready(tmp_path, g, stub, gloss_file=str(gl))
    assert "- Priya Nair" in p.prefetch("boudi r birthday kobe re", session_id="s1")
    assert "sister law" not in (home / "logs" / "sarathi-graph.log").read_text(encoding="utf-8").replace(
        "sister law birthday", "")


def test_provider_gloss_relative_path_and_bad_file(tmp_path, g21, stub):
    p, home = ready(tmp_path, g21, stub, gloss_file="no-such-gloss.txt")
    p.prefetch(POTTERY_Q, session_id="s1")
    p.prefetch(POTTERY_Q + " again", session_id="s1")
    warns = [e for e in read_log(home) if e["event"] == "config_warning" and e["key"] == "gloss_file"]
    assert len(warns) == 1 and "no-such" not in json.dumps(warns)
    (home / "rel.txt").write_text("bari = home\n", encoding="utf-8")
    q, _ = ready(tmp_path, g21, stub, gloss_file="rel.txt")
    assert q._gloss(q._sessions["s1"], "s1")("bari") == "bari home"


def test_provider_skeleton_logged_counts(tmp_path, stub):
    g = write_graph(tmp_path / "sk.json", json.loads(json.dumps(SK)))
    p, home = make_provider(tmp_path, g, stub, layers="literal", banglish_skeleton=True)
    assert "- Sourav Pal" in p.prefetch("Saurabh-er sathe dekha hobe", session_id="s1")
    lit = last(home, "recall")["literal"]
    assert lit["skeleton"] == 1 and lit["skeleton_ambiguous"] >= 1


# ================================================================ F. logs never carry text
def test_log_has_no_text_with_every_v21_key_on(tmp_path, g21, stub):
    gl = tmp_path / "gloss.txt"
    gl.write_text("chabi = zebrakey\nbari = home\n", encoding="utf-8")
    p, home = ready(tmp_path, g21, stub, note_level=True, semantic_confirm_cutoff=0.5, semantic_cutoff=0.6,
                    margin_graph_aware=True, neighbour_expansion=True, session_focus=True,
                    query_concat_previous=True, banglish_skeleton=True, gloss_file=str(gl))
    msgs = [ALLERGY_Q, CAT_Q, NEIGHBOUR_Q, "what grade is he at", POTTERY_Q, "wheel class?",
            "chabi ta bari te", "Nikhilʼr sathe quokka", "grade v3?"]
    for m in msgs:
        p.prefetch(m, session_id="s1")
    raw = (home / "logs" / "sarathi-graph.log").read_text(encoding="utf-8")
    for needle in ("peanuts", "cashews", "biscuit", "Biscuit", "allergic", "boulder", "kiln", "glaze", "zebrakey",
                   "chabi", "quokka", "wheel class", "2025-", "epipen", "15551234567"):
        assert needle not in raw, needle
    evs = [e for e in read_log(home) if e["event"] == "recall"]
    assert evs and all(isinstance(i, int) for e in evs for ln in e["notes"] for i in ln)
    assert {r[2] for e in evs for r in e["results"]} <= {"literal", "semantic", "neighbour", "focus"}


# ================================================================ E. eval hooks
CASES21 = ROOT / "eval" / "fixtures" / "cases_v21.jsonl"
GRAPH21 = ROOT / "eval" / "fixtures" / "graph_v21.json"


def run_eval(*args):
    cmd = [sys.executable, "-I", str(ROOT / "eval" / "run_eval.py"), "--graph", str(GRAPH21), "--cases",
           str(CASES21), "--owner-node", "Arjun Mehta", "--stub-embedder", *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300)


def test_eval_v21_keys_from_config_and_cli(tmp_path):
    conf = tmp_path / "sg.json"
    conf.write_text(json.dumps({"note_level": True, "semantic_confirm_cutoff": 0.6, "margin_graph_aware": True,
                                "neighbour_expansion": True, "session_focus": True, "banglish_skeleton": True,
                                "gloss_file": str(STARTER_GLOSS)}))
    j = tmp_path / "o.json"
    r = run_eval("--config", str(conf), "--split", "all", "--session", "--quiet", "--json", str(j),
                 "--no-session-focus", "--query-concat-previous")
    assert r.returncode == 0, r.stderr
    prm = json.loads(j.read_text())["params"]
    assert prm["note_level"] is True and prm["semantic_confirm_cutoff"] == 0.6 and prm["margin_graph_aware"]
    assert prm["neighbour_expansion"] and prm["banglish_skeleton"] and prm["gloss_file"] is True
    assert prm["session_focus"] is False and prm["query_concat_previous"] is True  # CLI wins over config
    assert "# v2.1: note_level=True" in r.stdout and "gloss_entries=" in r.stdout
    assert str(STARTER_GLOSS) not in r.stdout


def test_eval_new_keys_change_results(tmp_path):
    def totals(*a):
        j = tmp_path / f"t{len(list(tmp_path.iterdir()))}.json"
        r = run_eval("--split", "all", "--session", "--quiet", "--cutoff", "0.5", "--margin", "0.05",
                     "--json", str(j), *a)
        assert r.returncode == 0, r.stderr
        return json.loads(j.read_text())
    base = totals()
    v21 = totals("--note-level", "--neighbour-expansion", "--session-focus", "--banglish-skeleton",
                 "--gloss-file", str(STARTER_GLOSS))
    assert v21["totals"]["combined"]["recall"] > base["totals"]["combined"]["recall"]
    assert v21["note"]["hits"] > (base["note"]["hits"] or 0)
    assert any(lay == "neighbour" or lay == "focus" for c in v21["cases"] for _, lay in c["layers"]) or \
        v21["totals"]["combined"]["tp"] > base["totals"]["combined"]["tp"]
    noise = [c for c in v21["cases"] if not c["expected"]]
    assert all(not c["lit"] and not c["sem"] for c in noise)  # synthetic noise stays silent


def test_eval_sweep_confirm(tmp_path):
    j = tmp_path / "s.json"
    r = run_eval("--sweep-confirm", "--quiet", "--json", str(j), "--cutoff", "0.7")
    assert r.returncode == 0, r.stderr
    d = json.loads(j.read_text())["sweep_confirm"]
    vals = [row["confirm_cutoff"] for row in d["table"]]
    assert vals[0] == 0.0 and vals[1] == 0.55 and max(vals) == 0.69
    assert "semantic_confirm_cutoff" in d["recommendation"] and "# confirm recommendation" in r.stdout


def test_eval_sweep_confirm_refused_on_holdout():
    r = run_eval("--sweep-confirm", "--split", "holdout")
    assert r.returncode == 2 and "--sweep" in r.stderr


def test_eval_bad_gloss_file_exits_cleanly(tmp_path):
    r = run_eval("--gloss-file", str(tmp_path / "missing.txt"))
    assert r.returncode == 2 and "gloss_file" in r.stderr and "missing.txt" not in r.stderr


def test_eval_output_has_no_message_text(tmp_path):
    j = tmp_path / "o.json"
    r = run_eval("--split", "all", "--session", "--note-level", "--banglish-skeleton", "--json", str(j))
    assert r.returncode == 0, r.stderr
    msgs = [json.loads(x)["message"] for x in CASES21.read_text(encoding="utf-8").splitlines() if x.strip()]
    for blob in (r.stdout, j.read_text(encoding="utf-8")):
        for m in msgs:
            assert m not in blob
        for w in ("allergic", "boudi", "toner", "chabi", "Saurabh", "peanuts"):
            assert w not in blob, w
