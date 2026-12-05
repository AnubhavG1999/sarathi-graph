"""With every v2.1 key at its default, output equals 2.0 on every synthetic fixture.

The golden file was written by `python tests/golden_tool.py write` against the unmodified 2.0 plugin/ and eval/
(see that module). Provider traces must match exactly: the injected text and every decision-log event, with only
wall-clock fields (ts, ms, rank_ms) removed. Eval --json output must contain every 2.0 field with the 2.0 value;
v2.1 may add fields (for example new "params" keys) but may not change or drop one.
"""
from __future__ import annotations

import json

import pytest

import golden_tool as g

GOLD = json.loads(g.GOLDEN.read_text(encoding="utf-8"))


def _subset(gold, new, path="$"):
    """Every key of `gold` is in `new` with an equal value (recursively); lists must match element-wise."""
    if isinstance(gold, dict):
        assert isinstance(new, dict), path
        for k, v in gold.items():
            assert k in new, f"{path}.{k} missing"
            _subset(v, new[k], f"{path}.{k}")
    elif isinstance(gold, list):
        assert isinstance(new, list) and len(new) == len(gold), f"{path}: list length"
        for i, (a, b) in enumerate(zip(gold, new)):
            _subset(a, b, f"{path}[{i}]")
    else:
        assert gold == new, f"{path}: {gold!r} != {new!r}"


def test_golden_covers_every_fixture_and_variant():
    keys = set(GOLD["provider"])
    for graph, cases in g.FIXTURES:
        for v in g.VARIANTS:
            for mode in ("session", "fresh"):
                assert f"{graph}|{cases}|{v}|{mode}" in keys
    assert len(GOLD["eval"]) == len(g.FIXTURES) * len(g.EVAL_FLAGS)


@pytest.mark.parametrize("key", sorted(GOLD["provider"]))
def test_provider_defaults_equal_v20(key):
    graph, cases, vname, mode = key.split("|")
    new = json.loads(json.dumps(g.provider_trace(graph, cases, g.VARIANTS[vname], mode), ensure_ascii=False))
    gold = GOLD["provider"][key]
    assert len(new) == len(gold)
    for i, (a, b) in enumerate(zip(gold, new)):
        assert a["out"] == b["out"], f"step {i}: injected text differs"
        assert a["events"] == b["events"], f"step {i}: log events differ"


@pytest.mark.parametrize("key", sorted(GOLD["eval"]))
def test_eval_defaults_equal_v20(key):
    graph, cases, fname = key.split("|")
    new = json.loads(json.dumps(g.eval_trace(graph, cases, g.EVAL_FLAGS[fname]), ensure_ascii=False))
    _subset(GOLD["eval"][key], new)
