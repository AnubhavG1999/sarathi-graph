"""Sidecar request handling with a fake model (no fastembed needed), plus a real socket round trip through the
server's Handler and the plugin client."""
from __future__ import annotations

import json
import os
import stat
import sys
import threading

from conftest import ROOT

sys.path.insert(0, str(ROOT / "sidecar"))
from sarathi_embed import server  # noqa: E402

from plugin.embed_client import SocketEmbedder  # noqa: E402


class FakeModel:
    name = "fake/model"
    dim = 3

    def __init__(self):
        self.seen = []

    def embed(self, texts, kind):
        self.seen.append((kind, len(texts)))
        return [[1.0, 0.0, 0.0] for _ in texts]


def req(d) -> bytes:
    return json.dumps(d).encode()


def test_ping_and_embed():
    m = FakeModel()
    assert server.handle_request(m, req({"op": "ping"})) == {"ok": True, "model": "fake/model", "dim": 3}
    r = server.handle_request(m, req({"op": "embed", "kind": "query", "texts": ["a"]}))
    assert r["ok"] and r["vectors"] == [[1.0, 0.0, 0.0]] and m.seen == [("query", 1)]


def test_errors():
    m = FakeModel()
    assert server.handle_request(m, b"{nope")["error"] == "bad_request"
    assert server.handle_request(m, req({"op": "nuke"}))["error"] == "bad_op"
    assert server.handle_request(m, req({"op": "embed", "kind": "other", "texts": []}))["error"] == "bad_request"
    assert server.handle_request(m, req({"op": "embed", "kind": "query", "texts": [1]}))["error"] == "bad_request"
    big = req({"op": "embed", "kind": "passage", "texts": ["x"] * 1025})
    assert server.handle_request(m, big)["error"] == "too_large"
    assert server.handle_request(m, b"x" * (512 * 1024 + 1))["error"] == "too_large"
    assert m.seen == []


def test_prefix_table():
    assert server.PREFIXES["intfloat/multilingual-e5-small"] == ("query: ", "passage: ")
    assert server.PREFIXES["BAAI/bge-small-en-v1.5"] == ("", "")


def test_socket_roundtrip_and_permissions(short_tmp, caplog):
    sock = short_tmp / "run" / "embed.sock"
    server._prepare_socket(sock)
    old = os.umask(0o177)
    try:
        srv = server.Server(str(sock), server.Handler)
    finally:
        os.umask(old)
    os.chmod(sock, 0o600)
    srv.model = FakeModel()
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        assert stat.S_IMODE(os.stat(sock.parent).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(sock).st_mode) == 0o600
        emb = SocketEmbedder(str(sock), "fake/model")
        assert emb.ping() == "fake/model"
        with caplog.at_level("INFO", logger="sarathi_embed"):
            assert emb.embed(["private words here"], "query", 1.0) == [[1.0, 0.0, 0.0]]
        assert "private words" not in caplog.text and '"n_texts": 1' in caplog.text
    finally:
        srv.shutdown()
        srv.server_close()


def test_stale_socket_replaced_but_regular_file_refused(short_tmp):
    import socket as s
    p = short_tmp / "r" / "x.sock"
    p.parent.mkdir(mode=0o700)
    so = s.socket(s.AF_UNIX, s.SOCK_STREAM)
    so.bind(str(p))
    so.close()
    server._prepare_socket(p)
    assert not p.exists()
    p.write_text("not a socket")
    try:
        server._prepare_socket(p)
        raise AssertionError("should refuse")
    except SystemExit:
        pass


# ---------------------------------------------------------------- socket directory is never chmod-ed
def test_existing_shared_dir_refused_and_not_chmodded(short_tmp):
    d = short_tmp / "shared"
    d.mkdir()
    os.chmod(d, 0o755)
    try:
        server._prepare_socket(d / "x.sock")
        raise AssertionError("should refuse")
    except SystemExit as e:
        assert "group/others" in str(e)
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o755  # untouched


def test_symlinked_run_dir_refused(short_tmp):
    real = short_tmp / "real"
    real.mkdir(mode=0o700)
    link = short_tmp / "link"
    link.symlink_to(real)
    try:
        server._prepare_socket(link / "x.sock")
        raise AssertionError("should refuse")
    except SystemExit as e:
        assert "not a real directory" in str(e)


def test_missing_run_dir_created_0700(short_tmp):
    p = short_tmp / "a" / "b" / "x.sock"
    server._prepare_socket(p)
    assert stat.S_IMODE(os.stat(p.parent).st_mode) == 0o700


def test_non_dir_parent_refused(short_tmp):
    f = short_tmp / "file"
    f.write_text("x")
    try:
        server._prepare_socket(f / "x.sock")
        raise AssertionError("should refuse")
    except (SystemExit, OSError):
        pass


# ---------------------------------------------------------------- the real Handler over a socket
def _serve(short_tmp):
    sock = short_tmp / "h" / "e.sock"
    server._prepare_socket(sock)
    srv = server.Server(str(sock), server.Handler)
    srv.model = FakeModel()
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    return sock, srv


def _raw(sock, data: bytes) -> dict:
    import socket as s
    c = s.socket(s.AF_UNIX, s.SOCK_STREAM)
    c.settimeout(5)
    c.connect(str(sock))
    try:
        c.sendall(data)
        c.shutdown(s.SHUT_WR)
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = c.recv(65536)
            if not chunk:
                break
            buf += chunk
        return json.loads(buf)
    finally:
        c.close()


def _wait_log(caplog, needle: str, n: int = 1, timeout: float = 3.0) -> None:
    """The Handler logs AFTER writing its reply; wait until the line(s) arrive."""
    import time
    end = time.monotonic() + timeout
    while caplog.text.count(needle) < n and time.monotonic() < end:
        time.sleep(0.01)


def test_handler_oversized_line_without_newline(short_tmp, caplog):
    sock, srv = _serve(short_tmp)
    try:
        word = "zqxjsecretword "
        body = (word * ((512 * 1024) // len(word) + 10)).encode()  # > 512 KB, no newline
        with caplog.at_level("INFO", logger="sarathi_embed"):
            r = _raw(sock, body)
            _wait_log(caplog, '"error": "too_large"')
        assert r == {"ok": False, "error": "too_large"}
        assert srv.model.seen == []
        assert "zqxjsecretword" not in caplog.text and '"error": "too_large"' in caplog.text
    finally:
        srv.shutdown()
        srv.server_close()


def test_handler_logs_only_known_ops(short_tmp, caplog):
    sock, srv = _serve(short_tmp)
    try:
        with caplog.at_level("INFO", logger="sarathi_embed"):
            assert _raw(sock, b'{"op":"leakyclientval"}\n')["error"] == "bad_op"
            assert _raw(sock, b'{"op":"ping"}\n')["ok"] is True
            _wait_log(caplog, '"op": "ping"')
            _wait_log(caplog, '"op": "?"')
        assert "leakyclientval" not in caplog.text
        assert '"op": "?"' in caplog.text and '"op": "ping"' in caplog.text
    finally:
        srv.shutdown()
        srv.server_close()
