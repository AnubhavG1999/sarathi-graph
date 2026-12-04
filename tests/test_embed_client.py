from __future__ import annotations

import json
import socket
import time

import pytest

from fakesock import FakeServer, ok_reply
from plugin.embed_client import Breaker, EmbedError, SocketEmbedder


def code_of(fn):
    with pytest.raises(EmbedError) as e:
        fn()
    return e.value.code


def test_missing_socket_fails_fast(short_tmp):
    emb = SocketEmbedder(str(short_tmp / "nope.sock"), "m")
    t = time.perf_counter()
    assert code_of(lambda: emb.embed(["x"], "query", 1.0)) == "down"
    assert time.perf_counter() - t < 0.05


def test_stale_socket_file_is_down(short_tmp):
    p = str(short_tmp / "stale.sock")
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(p)
    s.close()  # file exists, nobody listening
    assert code_of(lambda: SocketEmbedder(p, "m").embed(["x"], "query", 0.5)) == "down"


def test_ok_roundtrip_and_ping(short_tmp):
    srv = FakeServer(str(short_tmp / "e.sock"), ok_reply("m", 4))
    try:
        emb = SocketEmbedder(str(short_tmp / "e.sock"), "m")
        assert emb.ping() == "m" and emb.dim == 4
        assert emb.embed(["a", "b"], "passage", 1.0) == [[1.0, 0, 0, 0]] * 2
        assert srv.requests[-1] == {"op": "embed", "kind": "passage", "texts": ["a", "b"]}
    finally:
        srv.close()


def test_tilde_expanded():
    assert not SocketEmbedder("~/x.sock").socket_path.startswith("~")


def test_timeout_respects_deadline(short_tmp):
    srv = FakeServer(str(short_tmp / "slow.sock"), ok_reply(), sleep=2.0)
    try:
        emb = SocketEmbedder(str(short_tmp / "slow.sock"), "m")
        t = time.perf_counter()
        assert code_of(lambda: emb.embed(["x"], "query", 0.1)) == "timeout"
        assert time.perf_counter() - t < 0.15
    finally:
        srv.close()


@pytest.mark.parametrize("payload,code", [
    (b"this is not json\n", "bad_response"),
    (b"[1,2]\n", "bad_response"),
    (b'{"ok":false,"error":"too_large"}\n', "error"),
    (b'{"ok":true,"model":"m","dim":4,"vectors":[[1,0,0]]}\n', "bad_response"),     # wrong length
    (b'{"ok":true,"model":"m","dim":4}\n', "bad_response"),                         # no vectors
    (b'{"ok":true,"model":"other","dim":4,"vectors":[[1,0,0,0]]}\n', "model_mismatch"),
    (b'{"ok":true,"model":"m","dim":4,"vectors":[[1,0,0,"x"]]}\n', "bad_response"),
    (b"", "bad_response"),                                                          # closed without reply
])
def test_bad_responses(short_tmp, payload, code):
    srv = FakeServer(str(short_tmp / "bad.sock"), lambda req: payload)
    try:
        emb = SocketEmbedder(str(short_tmp / "bad.sock"), "m")
        assert code_of(lambda: emb.embed(["x"], "query", 1.0)) == code
    finally:
        srv.close()


def test_dim_mismatch_after_ping(short_tmp):
    srv = FakeServer(str(short_tmp / "d.sock"), ok_reply("m", 4))
    try:
        emb = SocketEmbedder(str(short_tmp / "d.sock"), "m")
        emb.ping()
        srv.reply = ok_reply("m", 8)
        assert code_of(lambda: emb.embed(["x"], "query", 1.0)) == "bad_response"
    finally:
        srv.close()


def test_breaker_opens_and_recovers():
    now = [0.0]
    b = Breaker(fails=3, cooldown_s=300, clock=lambda: now[0])
    assert not b.failure() and not b.failure()
    assert b.failure() is True and b.is_open()
    now[0] = 299.0
    assert b.is_open()
    now[0] = 301.0
    assert not b.is_open()  # half-open: one more failure re-opens
    assert b.failure() is True and b.is_open()
    now[0] = 700.0
    assert not b.is_open()
    b.success()
    assert not b.failure()  # count reset by success
