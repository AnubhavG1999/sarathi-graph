# Changelog

## 2.0.0

Recall rewritten as two layers: literal names plus local semantic recall.

- **L1 literal:** whole-word, accent-folded matching of node names and aliases, with possessives. Short and
  common-word names need exact case. Ambiguous first names are dropped. The longest phrase wins.
- **L2 semantic:** local embeddings (BAAI/bge-small-en-v1.5) served by the new `sarathi-embed` sidecar over a unix
  socket. Nodes are scored by their best-matching chunk, and a node is injected only above a cutoff (0.70) and
  margin (0.04). L2 runs only when no name matched (`semantic_when_literal = "none_found"`). Any sidecar problem
  falls back to literal-only.
- Each node is injected at most once per session. The character budget is unchanged (`max_chars` 1200).
- `skip_patterns` silence system, cron and notification messages.
- `eval/run_eval.py`: an eval harness with calibration sweep. It prints names and scores only.
- On the maintainer's 130 real messages: precision 0.21 to 0.91, silence on noise 23% to 99%, and notes per
  message 2.2 to 0.42. Recall went from 0.85 to 0.70.
- The audience gate (`gate.py`) is unchanged from 1.0.0.
- 1.x tuning keys (`min_score`, `exact_boost`, `min_terms`, `relative_cutoff`) are accepted and ignored.

## 1.0.0

First version. An owner-only, read-only memory provider that ranked graph nodes with full-text BM25 scoring and an
exact-phrase boost, behind the same fail-closed audience gate.
