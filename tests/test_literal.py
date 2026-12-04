from __future__ import annotations

import json

import pytest

from conftest import FIXTURE_GRAPH
from plugin.index import _parse
from plugin.literal import LiteralMatcher


def nodes_of(spec: dict) -> dict:
    return _parse({"nodes": spec, "edges": []})


@pytest.fixture(scope="module")
def fx():
    nodes = _parse(json.loads(FIXTURE_GRAPH.read_text(encoding="utf-8")))
    return LiteralMatcher(nodes, owner_node="Arjun Mehta")


def names(m, text):
    return [h.node for h in m.match(text)]


def test_case_insensitive(fx):
    assert names(fx, "ask sam ortiz about sunday") == ["Sam Ortiz"]
    assert names(fx, "WIMMELSTADT is late") == ["Wimmelstadt"]


def test_possessives(fx):
    assert names(fx, "Sammy's car") == ["Sam Ortiz"]
    assert names(fx, "Sammy’s car") == ["Sam Ortiz"]
    assert names(fx, "Liam's trip") == ["Liam O'Connor"]
    assert names(fx, "Priya’s birthday") == ["Priya Nair"]


def test_plural_like_suffix_does_not_match(fx):
    assert names(fx, "Sammys and Priyas everywhere") == []


def test_accents(fx):
    assert names(fx, "jose called") == ["José Ortega"]
    assert names(fx, "JOSÉ called") == ["José Ortega"]


def test_devanagari_name(fx):
    assert names(fx, "राहुल वर्मा is here") == ["राहुल वर्मा"]
    assert names(fx, "राहुल is here") == ["राहुल वर्मा"]  # unique first name of a person


def test_multiword_alias_across_punctuation(fx):
    assert names(fx, "Sarathi-setup broke") == ["Sarathi setup"]


def test_longest_span_wins(fx):
    assert names(fx, "Sarathi setup is done") == ["Sarathi setup"]
    assert names(fx, "Sarathi is done") == ["Sarathi"]
    assert names(fx, "Pinecrest Climbing Gym at 8") == ["Pinecrest Climbing Gym"]  # not Climbing too


def test_no_substring(fx):
    assert names(fx, "Samsung phones") == []
    assert names(fx, "Climbingwall") == []


def test_short_alias_exact_case(fx):
    assert names(fx, "the AI paper") == ["AI Reading Group"]
    assert names(fx, "the ai paper") == []
    assert names(fx, "she said hi") == []
    assert names(fx, "SL fixed it") == ["Sam Lee"]
    assert names(fx, "sl fixed it") == []


def test_lowercase_short_alias_dropped():
    m = LiteralMatcher(nodes_of({"Jo March": {"type": "person", "aliases": ["jo"]}}))
    assert names(m, "jo is here") == []
    assert names(m, "Jo is here") == []  # 'jo' was dropped entirely; 'Jo March' needs both tokens
    assert names(m, "Jo March is here") == ["Jo March"]


def test_short_alias_uppercase_kept(fx):
    assert names(fx, "Jo is coming") == ["Jo March"]
    assert names(fx, "jo is coming") == []
    assert names(fx, "JO is coming") == []


def test_common_word_needs_exact_case(fx):
    assert names(fx, "check Home tonight") == ["Home"]
    assert names(fx, "going home tonight") == []
    assert names(fx, "HOME") == []


def test_common_word_lowercase_alias_dropped():
    m = LiteralMatcher(nodes_of({"Kitchen Reno": {"type": "project", "aliases": ["home", "plan"]}}))
    assert names(m, "home plan") == []


def test_extra_stoplist_forces_case():
    m = LiteralMatcher(nodes_of({"Atlas": {"type": "project", "aliases": []}}), extra_stop=["atlas"])
    assert names(m, "Atlas is shipping") == ["Atlas"]
    assert names(m, "an atlas of maps") == []


def test_extra_stoplist_is_accent_folded():
    # "José" in the stoplist must stop the folded token "jose", like message tokens are folded
    m = LiteralMatcher(nodes_of({"Jose": {"type": "project", "aliases": []}}), extra_stop=["José"])
    assert names(m, "Jose shipped") == ["Jose"]  # exact case still matches
    assert names(m, "jose shipped") == []
    assert names(m, "josé shipped") == []
    m2 = LiteralMatcher(nodes_of({"Jose": {"type": "project", "aliases": []}}), extra_stop=["  JOSÉ  "])
    assert names(m2, "jose shipped") == []


def test_short_caseless_script_explicit_alias_kept():
    # a 2-codepoint Bengali alias can never contain an uppercase letter; explicit -> kept, exact spelling
    m = LiteralMatcher(nodes_of({"Ma Sen": {"type": "person", "aliases": ["মা"]}}))
    assert names(m, "আজ মা ফোন করেছিল") == ["Ma Sen"]
    assert names(m, "মামা এসেছে") == []  # whole word only


def test_short_caseless_derived_first_name_still_needs_explicit():
    # derived first names in caseless scripts are not exempt (only explicit aliases are)
    m = LiteralMatcher(nodes_of({"মা সেন": {"type": "person", "aliases": []}}), min_len=3)
    assert names(m, "মা এসেছে") == []
    assert names(m, "মা সেন এসেছে") == ["মা সেন"]


def test_short_lowercase_latin_alias_still_dropped():
    m = LiteralMatcher(nodes_of({"Ed Stone": {"type": "person", "aliases": ["ed"]}}))
    assert names(m, "ed is here") == []


def test_colliding_first_names(fx):
    assert names(fx, "Sam is coming") == []  # Sam Ortiz vs Sam Lee: derived alias dropped
    assert fx.ambiguous >= 1
    assert names(fx, "Sam Lee is coming") == ["Sam Lee"]
    assert names(fx, "Sammy is coming") == ["Sam Ortiz"]  # explicit alias still works


def test_explicit_beats_derived():
    m = LiteralMatcher(nodes_of({
        "Sam Lee": {"type": "person", "aliases": []},
        "Sam's Bakery": {"type": "place", "aliases": ["Sam"]},
    }))
    assert names(m, "Sam called") == ["Sam's Bakery"]
    assert m.ambiguous == 0


def test_explicit_tie_is_dropped():
    m = LiteralMatcher(nodes_of({
        "Alex A": {"type": "person", "aliases": ["Lex"]},
        "Alex B": {"type": "person", "aliases": ["Lex"]},
    }))
    assert names(m, "Lex said") == []
    assert names(m, "Alex said") == []
    assert m.ambiguous == 2  # 'Lex' (explicit tie) + 'Alex' (shared first name)


def test_strict_case_surfaces_disambiguate():
    m = LiteralMatcher(nodes_of({
        "Artificial Intelligence": {"type": "interest", "aliases": ["AI"]},
        "Ai Tanaka": {"type": "person", "aliases": ["Ai"]},
    }))
    assert names(m, "AI news") == ["Artificial Intelligence"]
    assert names(m, "Ai called") == ["Ai Tanaka"]


def test_first_names_only_for_persons_and_min_len():
    m = LiteralMatcher(nodes_of({
        "Climbing Gym": {"type": "place", "aliases": []},
        "Al Green": {"type": "person", "aliases": []},
    }))
    assert names(m, "climbing today") == []
    assert names(m, "Al called") == []


def test_first_names_off():
    m = LiteralMatcher(nodes_of({"Priya Nair": {"type": "person", "aliases": []}}), first_names=False)
    assert names(m, "Priya called") == []
    assert names(m, "Priya Nair called") == ["Priya Nair"]


def test_owner_never_hit_and_blocks_shorter(fx):
    assert names(fx, "Arjun here") == []
    assert names(fx, "Arjun Mehta here") == []
    m = LiteralMatcher(nodes_of({
        "Arjun Mehta": {"type": "person", "aliases": []},
        "Mehta Family": {"type": "group", "aliases": ["Mehta"]},
    }), owner_node="Arjun Mehta")
    assert names(m, "Arjun Mehta called") == []  # owner span consumes 'mehta'
    assert names(m, "the Mehta clan") == ["Mehta Family"]
    assert m.owner_names() == frozenset({"Arjun Mehta"})


def test_owner_by_alias(fx):
    m = LiteralMatcher(fx and nodes_of({"Arjun Mehta": {"type": "person", "aliases": ["AM"]}}), owner_node="am")
    assert m.owner_names() == frozenset({"Arjun Mehta"})


def test_one_hit_per_node_ordered(fx):
    hits = fx.match("Priya, then Tomasz, then Priya Nair again, then Kolkata")
    assert [h.node for h in hits] == ["Priya Nair", "Tomasz Nowak", "Kolkata"]
    assert hits[0].start < hits[1].start < hits[2].start


def test_digit_only_alias_dropped():
    m = LiteralMatcher(nodes_of({"Flat": {"type": "place", "aliases": ["42"]}}))
    assert names(m, "room 42 please") == []


@pytest.mark.parametrize("msg", [
    "try it out",
    "is the subscription powering you worth it?",
    "the menu bar app keeps crashing after the update",
    "can you set a reminder",
    "plan the week for me",
    "the home screen widgets are broken again",
    "run the tests again please",
])
def test_brief_noise_messages_silent(fx, msg):
    assert names(fx, msg) == []
