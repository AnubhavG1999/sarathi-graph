# Changelog

## 2.2.0 (2026-12-05)

Temporal notes. A note can now be an object that records when a fact ended or which note replaced it, and only
current notes are used. String notes behave exactly as before, so a graph with only string notes produces
byte-identical output to 2.1. `gate.py` is unchanged.

- **Note objects.** `{"id", "text", "recorded", "valid_from", "valid_to", "superseded_by", "source"}`; only `id`
  and `text` are required. See the README section "Temporal notes (2.2.0)".
- **Current only.** A note with `superseded_by`, or with a `valid_to` that is today or earlier, is never injected,
  never embedded for semantic recall, and never counted in rare-term statistics. Object notes with missing or
  blank text are ignored.
- **Expiry reparse.** The plugin remembers the earliest future `valid_to` and re-reads the graph once that date
  arrives, even if the file is unchanged. The semantic index then rebuilds without the expired note. Graphs
  without a future `valid_to` are never re-read unless the file changes.
- **Tests.** `tests/test_temporal_notes.py` checks string-only output against a golden file made from the 2.1
  plugin, current-only injection and embedding, and the expiry reparse.
- **Upgrade order.** Install 2.2.0 before writing object notes. Earlier versions silently skip them.

## 2.1.0 (2026-12-04)

Eval v2 and an opt-in staged recall pipeline. With default config, recall output is identical to 2.0, and
`gate.py` is unchanged. On the maintainer's private set none of the new pipeline keys improved recall beyond
noise, so all of them default to off; adding the owner's own phrasings as graph aliases did help. See the README
section "Measured results and what did not help".

### v2.1 staged recall pipeline

Every new key is off by default, and with all of them off the injected text and the decision log are identical
to 2.0 on every synthetic fixture (`tests/test_v21_equivalence.py`, against traces recorded from the unmodified
2.0 code). `gate.py` is unchanged. No new dependency; the plugin is still standard library only.

- **Pipeline.** Recall moved out of `provider._prefetch` into `plugin/recall.py` as four stages: candidates,
  scoring, admission, packing. The provider keeps the gate, config reload, sidecar client and logging.
- **Note-level selection** (`note_level`). Embeds every note; `SemanticIndex.rank()` now returns every chunk's
  score per node (`SemHit.chunks`); lines show matched notes first (at most 2), then the newest whole notes
  within `max_chars_per_node`, then edges; the session dedupes per note id (a hash of node and note text), so a
  later question can bring a different note of the same node. Literal hits embed the query to order their notes.
- **Two-band admission** (`semantic_confirm_cutoff`, `margin_graph_aware`). A confirm band below the cutoff
  admits only when the message shares a rare graph term (IDF over node terms) with the node; lexical overlap
  alone never admits. The margin can be measured against the best non-neighbour, so neighbours form a cluster.
  `NodeDoc` gains `nbrs` (1-hop neighbour names); `NodeDoc.terms` is now used.
- **Neighbour expansion** (`neighbour_expansion`): a literal hit scores only its node's 1-hop neighbours and admits
  at most one, instead of skipping L2.
- **Session focus** (`session_focus`): the last 3 recalled nodes per session, in RAM, scope short and pronoun
  messages; cleared on gate close, reset and rewind. **Previous message** (`query_concat_previous`): a short
  message is embedded with the previous owner message.
- **Banglish** (`banglish_skeleton`, `gloss_file`): spelling-skeleton name matching with Bengali and Devanagari
  transliteration, a 5-letter minimum and the ambiguity rule; glued case suffixes split after apostrophe-like
  letters; an owner-editable gloss lexicon appended to the embedded query, with a starter file
  (`plugin/gloss_starter.txt`, about 60 generic words, no names).
- **Logging.** `semantic.rank_ms` (timing only) on every ranked message. With the new keys on: `semantic.admit`,
  `semantic.stop`, `semantic.scope`, `semantic.concat`, `literal.skeleton`, `literal.skeleton_ambiguous`, and
  `notes` (note indexes) on `recall` events. Result layers may be `neighbour` or `focus`. No text is logged.
- **Eval.** `run_eval.py` now runs `plugin/recall.py` instead of its own copy of the selection logic. New flags
  for every v2.1 key (also read from `--config`), and `--sweep-confirm` for the confirm band (dev split only).
  JSON output adds per-case `layers`, the v2.1 keys under `params`, and `sweep_confirm`. Behaviour change for
  non-default runs only: semantic status `full` (literal hits filled `top_k`) and `no_vectors` are now reported
  as the provider reports them. `eval/inject_adapter.py` gains `note_hit_lines`.
- **Fixtures and tests.** New synthetic `eval/fixtures/graph_v21.json` and `cases_v21.jsonl` (old-note, short
  follow-up, multi-node, Banglish, Banglish noise). `tests/golden_tool.py` and `tests/golden/v20_traces.json`
  for the equivalence check; `tests/test_v21.py` for each new piece, the no-text log check with every key on,
  and the focus-cleared-on-gate-close check.

### Eval v2

Eval harness only. `plugin/` is unchanged by this part.

- Case format: optional `tags` (list), `id` (stable; derived from a hash of the message when absent) and
  `expected_note` (substring). 2.0 case files load unchanged.
- `eval/split.py`: deterministic dev/holdout split (60/40), stratified by primary tag and keyed by a hash of the
  case id. Writes an ids-only sidecar (`<cases>.split.json`, mode 0600) and keeps existing assignments when cases
  are added.
- `run_eval.py --split dev|holdout|all` (default `dev`). `--sweep` is refused outside dev. Runs that include
  holdout print `HOLDOUT: do not tune on this`.
- Reporting: per-tag table (n, precision, recall, silence on noise rows), seeded bootstrap 95% intervals
  (2000 resamples) for precision, recall and silence, and the dev minus holdout gap with `--split all`. The JSON
  output carries per-case outcomes keyed by id.
- Note-level scoring for `expected_note`, through an eval-only adapter (`eval/inject_adapter.py`) that rebuilds
  the injected text with the provider's formatting helpers.
- `eval/compare.py`: paired comparison of two runs, with wins, losses and ties per tag and a two-sided exact sign
  test.
- `eval/label.py`: offline labelling CLI for capture files (outputs mode 0600, terminal only).
  `eval/capture_template.md` documents an opt-in capture design. No capture code was added.
- New synthetic fixture `eval/fixtures/cases_v2.jsonl` and split sidecars for both fixtures.
- Default `run_eval.py` runs now score the dev split only; pass `--split all` for the old behaviour.
- New `--sweep-range LO:HI` for `run_eval.py` (step 0.01, default `0.60:0.92`, the same grid as before).
  `--sweep-range 0.30:0.95` gives a wide sweep for models with other similarity scales. The config still clamps
  `semantic_cutoff` to 0.5-0.99.

### Docs

- README: 2.1.0 summary, "Measured results and what did not help" (510-message private set, embedding model
  comparison, per-key results), privacy notes per new config key, dev/holdout discipline, prerequisites table.
- `plugin/plugin.yaml` version 2.1.0.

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
