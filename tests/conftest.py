"""Shared fixtures. Synthetic data only; no network; the stub embedder stands in for the sidecar."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from plugin import semantic  # noqa: E402
from plugin.embed_client import EmbedError  # noqa: E402
from stub_embedder import StubEmbedder  # noqa: E402

FIXTURE_GRAPH = ROOT / "eval" / "fixtures" / "graph.json"
OWNER = "15551234567"
OWNER_KW = {"platform": "whatsapp", "agent_context": "primary", "chat_type": "dm", "user_id": OWNER,
            "chat_id": f"{OWNER}@s.whatsapp.net"}


@pytest.fixture(autouse=True)
def _clean_registry():
    semantic.reset_registry()
    yield
    semantic.reset_registry()


@pytest.fixture
def short_tmp():
    """Short dir for unix sockets (macOS sun_path limit is 104 bytes)."""
    d = tempfile.mkdtemp(prefix="sg-", dir="/tmp")
    yield Path(d)
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def stub():
    return StubEmbedder(error_cls=EmbedError)


def write_graph(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture
def graph_file(tmp_path):
    p = tmp_path / "graph.json"
    shutil.copy(FIXTURE_GRAPH, p)
    return p


def make_home(tmp_path: Path, graph: Path, **cfg) -> Path:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    conf = {"graph_path": str(graph), "owner_ids": [OWNER], "owner_node": "Arjun Mehta",
            "semantic_socket": str(tmp_path / "no-such.sock"), "semantic_model": "stub-bow-512",
            "semantic_cutoff": 0.5, "semantic_margin": 0.05}
    conf.update(cfg)
    (home / "sarathi-graph.json").write_text(json.dumps(conf), encoding="utf-8")
    return home


def make_provider(tmp_path: Path, graph: Path, stub=None, session="s1", kw=None, **cfg):
    from plugin.provider import SarathiGraphProvider

    home = make_home(tmp_path, graph, **cfg)
    factory = (lambda sock, model: stub) if stub is not None else None
    p = SarathiGraphProvider(embedder_factory=factory)
    p.initialize(session, hermes_home=str(home), **(kw if kw is not None else OWNER_KW))
    return p, home


def wait_vectors(p, session="s1", timeout=10.0):
    """Trigger a sync via a prefetch-free path and wait for the build thread."""
    st = p._sessions[session]
    st.index.refresh()
    sem = p._sem_index(st)
    sem.sync(*st.index.snapshot_keyed())
    assert sem.wait(timeout)
    return sem


def read_log(home: Path) -> list[dict]:
    f = home / "logs" / "sarathi-graph.log"
    if not f.exists():
        return []
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
