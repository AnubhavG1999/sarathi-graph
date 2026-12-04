"""The audience gate is pinned: gate.py must not change silently, and nothing (graph read, embedding, socket,
registry) happens before it passes."""
from __future__ import annotations

import hashlib
import json

import pytest

from conftest import OWNER, OWNER_KW, ROOT, make_provider, read_log
from plugin import semantic

MSG = "Ask Sam Ortiz if he's free Sunday for climbing at Pinecrest"


# SHA-256 of plugin/gate.py as shipped in 1.0.0 and 2.0.0. A change to the gate is a security change: review it,
# then update this pin in the same commit.
GATE_SHA256 = "2bcf2651c4f4c728911a0f934109970dc0212f6a3114d110e2580f3f85e4c76a"


def test_gate_identical():
    assert hashlib.sha256((ROOT / "plugin" / "gate.py").read_bytes()).hexdigest() == GATE_SHA256


def test_owner_gets_recall(tmp_path, graph_file, stub):
    p, _ = make_provider(tmp_path, graph_file, stub)
    assert "Sam Ortiz" in p.prefetch(MSG, session_id="s1")


DENIED = [
    ("non_owner", {**OWNER_KW, "user_id": "15550000000"}),
    ("group_chat_id", {**OWNER_KW, "chat_id": "123456789-1@g.us"}),
    ("group_chat_type", {**OWNER_KW, "chat_type": "group"}),
    ("agent_context_missing", {k: v for k, v in OWNER_KW.items() if k != "agent_context"}),
    ("subagent", {**OWNER_KW, "agent_context": "subagent"}),
    ("wrong_platform", {**OWNER_KW, "platform": "telegram"}),
    ("alt_id_non_owner", {**OWNER_KW, "user_id_alt": "15550000000"}),
]


@pytest.mark.parametrize("name,kw", DENIED, ids=[d[0] for d in DENIED])
def test_denied_does_nothing(tmp_path, graph_file, stub, name, kw):
    p, home = make_provider(tmp_path, graph_file, stub, kw=kw)
    assert p.prefetch(MSG, session_id="s1") == ""
    assert stub.calls == {"query": 0, "passage": 0}
    assert semantic._REGISTRY == {}
    assert p._sessions["s1"].index is None  # graph never loaded
    assert any(e["event"] == "recall_denied" for e in read_log(home))


def test_pinned_chat_mismatch(tmp_path, graph_file, stub):
    kw = {**OWNER_KW, "gateway_session_key": f"agent:main:whatsapp:dm:{OWNER}@s.whatsapp.net"}
    p, _ = make_provider(tmp_path, graph_file, stub, kw=kw, owner_chat_ids=["999999999@lid"])
    assert p.prefetch(MSG, session_id="s1") == ""
    assert stub.calls["query"] == 0 and semantic._REGISTRY == {}


def test_unknown_session_denied(tmp_path, graph_file, stub):
    p, _ = make_provider(tmp_path, graph_file, stub)
    assert p.prefetch(MSG, session_id="never-initialized") == ""


def test_non_owner_author_closes_gate(tmp_path, graph_file, stub):
    p, _ = make_provider(tmp_path, graph_file, stub)
    p.on_turn_start(1, "hi", session_id="s1", author_id="15550000000")
    assert p.prefetch(MSG, session_id="s1") == ""
    p.on_turn_start(2, "hi", session_id="s1", author_id=OWNER)  # owner again: stays closed
    assert p.prefetch(MSG, session_id="s1") == ""


def test_config_reload_cannot_open_gate(tmp_path, graph_file, stub):
    p, home = make_provider(tmp_path, graph_file, stub, kw={**OWNER_KW, "user_id": "15550000000"})
    assert p.prefetch(MSG, session_id="s1") == ""
    cfg = json.loads((home / "sarathi-graph.json").read_text())
    cfg["owner_ids"] = ["15550000000"]  # would now match, but reload may only tighten
    (home / "sarathi-graph.json").write_text(json.dumps(cfg) + " ")
    assert p.prefetch(MSG, session_id="s1") == ""
    assert stub.calls["query"] == 0


def test_config_reload_closes_gate(tmp_path, graph_file, stub):
    p, home = make_provider(tmp_path, graph_file, stub)
    assert p.prefetch(MSG, session_id="s1")
    cfg = json.loads((home / "sarathi-graph.json").read_text())
    cfg["enabled"] = False
    (home / "sarathi-graph.json").write_text(json.dumps(cfg) + "  ")
    assert p.prefetch("Priya Nair birthday plans for next month", session_id="s1") == ""


def test_no_tools_no_system_block(tmp_path, graph_file, stub):
    p, _ = make_provider(tmp_path, graph_file, stub)
    assert p.system_prompt_block() == ""
    assert p.get_tool_schemas() == []
    assert p.queue_prefetch(MSG, session_id="s1") is None
    assert p.is_available() is True
