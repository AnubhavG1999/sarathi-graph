from __future__ import annotations

import pytest

from plugin.text import tokenize, tokenize_spans

CASES = ["Sam's climbing", "José’s café", "Sarathi-setup", "राहुल वर्मा आया", "ঋতুপর্ণা ok", "½ x", "ﬁne", "Ångström!",
         "", "...", "a-b_c d"]


@pytest.mark.parametrize("s", CASES)
def test_tokens_match_tokenize(s):
    assert [t for t, _, _ in tokenize_spans(s)] == tokenize(s)


def test_offsets_point_into_original():
    s = "Hi José’s Sarathi-setup"
    assert [s[a:b] for _, a, b in tokenize_spans(s)] == ["Hi", "José", "s", "Sarathi", "setup"]


def test_possessive_splits():
    assert [t for t, _, _ in tokenize_spans("Sam's")] == ["sam", "s"]
    assert [t for t, _, _ in tokenize_spans("Sam’s")] == ["sam", "s"]


def test_indic_vowel_signs_kept():
    toks = [t for t, _, _ in tokenize_spans("राहुल")]
    assert toks == ["राहुल"]
