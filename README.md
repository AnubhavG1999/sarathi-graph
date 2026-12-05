# sarathi-graph

A read-only [Hermes](https://github.com/NousResearch/hermes-agent) memory provider. On each of the owner's own
messages it looks up the people, places, projects and decisions the message refers to in a JSON knowledge graph,
and injects their notes into the owner's turn. It never writes to the graph, has no tools, adds nothing to the
system prompt, and stays silent in every chat that is not the owner's own 1:1 conversation.

**2.1.0 in brief.** Eval v2 adds a dev/holdout split, bootstrap intervals, per-tag tables and paired comparison.
Recall now runs as a staged pipeline with opt-in building blocks, all off by default. With defaults, recall
output is identical to 2.0. The audience gate (`gate.py`) is unchanged. See
[Measured results and what did not help](#measured-results-and-what-did-not-help).

## Contents

- [How recall works](#how-recall-works)
- [Privacy model](#privacy-model)
- [Requirements](#requirements)
- [Install](#install)
- [Graph format](#graph-format)
  - [Temporal notes (2.2.0)](#temporal-notes-220)
- [Results](#results)
- [Measured results and what did not help](#measured-results-and-what-did-not-help)
- [Cost](#cost)
- [Sidecar resource use](#sidecar-resource-use)
- [Troubleshooting](#troubleshooting)
- [Undo / uninstall](#undo--uninstall)
- [Development](#development)
- [License](#license)

## How recall works

Recall runs once per user turn, in `prefetch()`, and has two layers.

**L1 literal** (`plugin/literal.py`, always on). A node fires when its name or one of its aliases appears in the
message as a whole-word phrase.

- Matching is Unicode-aware and folds accents, so `José` matches `jose`.
- Possessives match (`Sam's`, `Sam’s`). `Samsung` never matches `Sam`.
- Phrases shorter than `literal_min_len`, or made only of common words, need exact case (`AI`, `Home`). If such a
  phrase has no capital letter it is dropped.
- An explicit alias in a script without letter case (for example a 2-letter Bengali name) is kept and matched by
  exact spelling.
- A person's first name counts as an alias only if no other person shares it. With `Sam Ortiz` and `Sam Lee` in
  the graph, a bare "Sam" matches nobody.
- The longest phrase wins (`Pinecrest Climbing Gym`, not `Climbing`).
- The owner's own node (`owner_node`) consumes its span but is never recalled.

**L2 semantic** (`plugin/semantic.py`, `plugin/embed_client.py`). This layer runs only when L1 matched no node in
the message (`semantic_when_literal = "none_found"`). Each node is split into chunks: one card (name, type,
aliases, edges) and one chunk per recent note. A local sidecar embeds the chunks with BAAI/bge-small-en-v1.5 over
a unix socket. A node's score is the best cosine similarity over its chunks. The top node is injected only if:

- its score is at least `semantic_cutoff` (0.70), and
- it leads the next node by at least `semantic_margin` (0.04).

At most `semantic_top_k` (1) node comes from this layer. Messages shorter than `semantic_min_words` (4) words skip
it. If the sidecar has any problem (down, slow, bad reply, wrong model, circuit breaker open), L2 is skipped and
recall falls back to literal-only.

**Merge and budget.** Literal hits come first, in the order they appear in the message. Semantic hits fill the
remaining `top_k` (3) slots.

- Each node is injected at most once per session.
- Each node's line is capped at `max_chars_per_node` (600) and the whole block at `max_chars` (1200).
- Messages that match `skip_patterns` (system, cron and notification messages by default) skip both layers.

The injected block looks like this:

```
[sarathi-graph] Owner's notes possibly relevant to this message:
- Sam Ortiz (person; aka Sammy): 2026-09-14: His son starts kindergarten this fall.; 2026-05-20: ... | Sam Ortiz does Climbing
```

### v2.1 staged pipeline (opt-in)

Recall runs as four stages in `plugin/recall.py`: candidates, scoring, admission, packing. The provider keeps
the gate, config reload, sidecar client and logging; the eval calls the same pipeline. Every v2.1 key below is
off by default, and with all of them off the output is identical to 2.0 (proved by
`tests/test_v21_equivalence.py` on every synthetic fixture). On the maintainer's data none of them improved
recall (see [Measured results and what did not help](#measured-results-and-what-did-not-help)), so they are
offered as building blocks, not recommended settings. Turn them on one at a time and check each with the eval on
your own data.

- **Note-level selection** (`note_level`). Every note is embedded, not only the last `semantic_max_notes`. The
  ranker keeps each note's score. A node's line shows its best-matching notes first (at most 2), then the newest
  notes while `max_chars_per_node` lasts (whole notes only), then edges. For a literal hit the query is embedded
  anyway, only to choose which of that node's notes to show. Dedup is per note: a node already injected in the
  session comes back when the message matches one of its notes that has not been shown yet (score at or above
  `semantic_cutoff`), and then only that note is shown.
- **Two-band admission** (`semantic_confirm_cutoff`, `margin_graph_aware`). Scores at or above
  `semantic_cutoff` admit as before (strong band). Scores in [`semantic_confirm_cutoff`, `semantic_cutoff`)
  admit only if the message shares a rare term with the node: a term that at most max(2, 10% of nodes) contain
  (document frequency over the graph). Below the confirm band nothing is admitted, whatever the word overlap;
  lexical overlap alone never admits. With `margin_graph_aware`, the margin is measured against the best node
  that is not a 1-hop neighbour of the nodes above it, so a person and their shared interest no longer cancel
  each other out.
- **Neighbour expansion** (`neighbour_expansion`). Under `semantic_when_literal = "none_found"`, a literal hit no
  longer switches L2 off. Instead only the 1-hop neighbours of the literal hits are scored, and at most one of
  them is admitted through the normal bands and margin. Other nodes cannot be admitted this way.
- **Session focus** (`session_focus`). The last 3 recalled nodes are kept in RAM for the session. A message with
  no literal hit that is short (fewer than `semantic_min_words` words) or has a third-person pronoun (he, she,
  his, her, they, oke, tar, woh, uska, ...) and at most 12 words searches only the focus nodes and their
  neighbours, with the normal bands. Focus is cleared when the gate closes, on a session reset or rewind, and is
  never inherited by a new session.
- **Previous message** (`query_concat_previous`). A message shorter than `semantic_min_words` words is embedded
  together with the previous owner message of the same session. The previous message is kept in RAM only while
  this key is on, and is cleared with the focus.
- **Banglish names** (`banglish_skeleton`). A second literal pass matches names by spelling skeleton:
  romanization variants are folded (aa/a, ee/i, oo/u, au and ou/o, sh/s, v and w/b, ph/f, aspirated consonants,
  doubled letters) and Bengali and Devanagari script are transliterated, so `Sourav`, `Saurabh` and `সৌরভ` meet.
  Only names and aliases whose every word has at least 5 letters take part, message words must have at least 5
  letters too, and a skeleton shared by two nodes fires for neither (the same ambiguity rule as first names).
  The key also splits a Bengali case suffix (er, r, ke, re, der, ...) glued to a known name by an
  apostrophe-like letter such as U+02BC (`Priyaʼr`). Plain apostrophes and hyphens (`Priya'r`, `Priya-r`) already
  worked in 2.0.
- **Gloss lexicon** (`gloss_file`). An owner-editable file maps Banglish words to English
  (`boudi = sister-in-law elder brother's wife`). The glosses of words found in a message are appended to the text
  embedded for L2 (and used by the rare-term check). `plugin/gloss_starter.txt` is a starter of about 60
  generic kinship and everyday words with no personal names; copy it, edit it, and point `gloss_file` at the
  copy. A relative path is read from `~/.hermes`.

New log fields, present only when the matching key is on: `semantic.admit` (`[node, "strong" | "confirm"]`) and
`semantic.stop` (why admission ended: `margin`, `no_rare_term`, `below_cutoff`, `top_k`, `end`);
`semantic.scope` (`neighbour` or `focus`); `semantic.concat`; `literal.skeleton` and
`literal.skeleton_ambiguous` (counts); `notes` on `recall` events (note indexes per result line). Result rows
carry the layer `literal`, `semantic`, `neighbour` or `focus`. `semantic.rank_ms` (time spent ranking chunks, a
timing only) is logged whenever L2 ranks, in 2.0 mode too.

## Privacy model

- **Owner-only, fail-closed gate** (`plugin/gate.py`). Recall happens only when all of these hold:
  - the author (`user_id`, and `user_id_alt` if present) is one of `owner_ids`;
  - the agent context is `primary`;
  - the chat is a 1:1 chat on an allowed platform;
  - the chat is one of `owner_chat_ids`, if you set that key.

  Otherwise `prefetch()` returns an empty string before any graph read, embedding call or socket I/O. Any unknown
  or missing value counts as "deny".
- **Never in groups, subagents or cron.** Group chat ids, non-`primary` agent contexts and unknown sessions are
  denied. A non-owner author turn closes the gate for the rest of the session. A config reload can only close the
  gate, never open it.
- **Read-only.** The plugin never writes to the graph. It ignores `circles`, `tags` and `phone` fields entirely.
- **No network after a one-time model download.** The plugin uses only the Python standard library. The sidecar
  loads the model from a local cache with `HF_HUB_OFFLINE=1` and listens on a unix socket only (no TCP).
  `install.sh` prints the sidecar's network sockets after start; the list should be empty.
- **Unix socket only.** The socket directory (`~/.hermes/run`) is created `0700`. The socket file is `0600`.
- **Logs carry names and scores only.** `~/.hermes/logs/sarathi-graph.log` records node names, scores, counts,
  statuses and timings. Message text and note text are never logged. The sidecar log records request counts and
  timings, not text. The embedding cache (`~/.hermes/cache/sarathi-graph/`, file `0600`, directory `0700`) does
  contain the vectors of your note chunks, so treat it like the graph itself.
- **v2.1 keys add no new exposure.** They change only what is selected from the graph for the owner's own gated
  turn. Session focus and the previous message (`session_focus`, `query_concat_previous`) are held in RAM per
  session, never written to disk or the log, and cleared when the gate closes, on reset or rewind; a new session
  starts empty. With `note_level`, the embedding cache holds a vector for every note instead of the newest 12,
  so it grows with the graph. The gloss lexicon is read locally and its words are never logged. New log fields
  are node names, note indexes, counts, bands, reason codes and timings only. The gate (`gate.py`) is unchanged.

## Requirements

| prerequisite | needed for | notes |
|---|---|---|
| Hermes with memory-provider plugins | everything | `memory.provider` in `~/.hermes/config.yaml` |
| Python 3.12 | everything | the plugin uses only the standard library |
| macOS | semantic layer | the sidecar runs as a launchd agent and `install.sh` is a zsh script |
| about 70 MB disk, about 160 MB RAM | semantic layer | model and sidecar process |
| [uv](https://github.com/astral-sh/uv) | optional | without it, `install.sh` uses `python3.12 -m venv` and pip |

- Without the sidecar the plugin still works on any platform, in literal-only mode (`"layers": "literal"`).
- The gate understands WhatsApp-style ids (`<number>@s.whatsapp.net`, `<id>@lid`, `@g.us` groups). It has been
  used only on the WhatsApp gateway.

## Install

### 1. Plugin

```sh
mkdir -p ~/.hermes/plugins
cp -R plugin ~/.hermes/plugins/sarathi-graph
```

Select it as the memory provider in `~/.hermes/config.yaml`. Hermes allows one external provider at a time.

```yaml
memory:
  provider: sarathi-graph
```

Create `~/.hermes/sarathi-graph.json`:

```json
{
  "graph_path": "~/notes/graph.json",
  "owner_ids": ["15551234567"],
  "owner_node": "Your Name"
}
```

Restart the Hermes gateway. To run literal-only, add `"layers": "literal"` and skip step 2.

### 2. Sidecar (semantic layer, macOS)

```sh
sidecar/install.sh --download
```

The script:

1. stops any running copy;
2. creates `~/.hermes/tools/sarathi-embed/.venv` and installs the hash-pinned `sidecar/requirements.lock`;
3. downloads the model once into `~/.hermes/tools/sarathi-embed/models`. This is the only network step;
4. installs the launchd agent `ai.sarathi.embed`;
5. waits for a ping on `~/.hermes/run/sarathi-embed.sock`.

If a model cache already exists at `sidecar/models`, run the script without `--download` and it copies that cache
instead. Set `UV=/path/to/uv` to choose a specific uv binary.

### Config keys (`~/.hermes/sarathi-graph.json`)

| key | default | notes |
|---|---|---|
| `graph_path` | (required) | path to the graph JSON; reloaded when the file changes |
| `owner_ids` | (required) | owner user ids, list or comma-separated |
| `owner_chat_ids` | `[]` | optional: pin recall to these chat ids |
| `owner_node` | `""` | the owner's node (name or alias); never recalled |
| `platforms` | `["whatsapp"]` | platforms where recall may run |
| `enabled` | `true` | `false` turns recall off (applies on the next message) |
| `top_k` | 3 | max nodes per message, both layers (1-10) |
| `max_chars` | 1200 | budget for the whole injected block (200-4000) |
| `max_chars_per_node` | 600 | cap per node line (150-2000) |
| `layers` | `"literal,semantic"` | `"literal"` turns L2 off on the next message, no restart |
| `literal_min_len` | 3 | shorter names and aliases need exact case (2-6) |
| `literal_first_names` | `true` | unique person first names count as aliases |
| `literal_stoplist` | `""` | extra words that force exact case, comma-separated |
| `semantic_socket` | `~/.hermes/run/sarathi-embed.sock` | sidecar socket |
| `semantic_model` | `BAAI/bge-small-en-v1.5` | must equal the sidecar's `--model`, otherwise L2 is off (`model_mismatch`) |
| `semantic_cutoff` | 0.70 | minimum similarity (0.5-0.99) |
| `semantic_margin` | 0.04 | minimum lead over the next node (0-0.3) |
| `semantic_when_literal` | `"none_found"` | `"none_found"` skips L2 when L1 matched anything; `"always"` runs it anyway |
| `semantic_top_k` | 1 | max semantic nodes per message (0-3) |
| `semantic_min_words` | 4 | shorter messages skip L2 (1-20) |
| `semantic_timeout_ms` | 250 | sidecar query timeout (50-1000) |
| `semantic_max_notes` | 12 | most recent notes embedded per node (1-50); ignored when `note_level` is on |
| `skip_patterns` | system / cron / notification prefixes | regex list; a match skips both layers; invalid regexes are dropped and logged once |
| `reinject_on_change` | `false` | re-inject a node in the same session when its notes change |
| `show_indicator` | `false` | show the "recalled N memories" indicator in chat |
| `note_level` | `false` | v2.1: embed every note, show matched notes first (max 2) then newest, dedupe per note. Privacy: the embedding cache then holds a vector for every note, not only the newest 12 |
| `semantic_confirm_cutoff` | 0 | v2.1: lower edge of the confirm band; 0 = off; otherwise 0.5-0.99 and must be below `semantic_cutoff` to take effect. Privacy: no new data kept; logs gain band and reason codes only |
| `margin_graph_aware` | `false` | v2.1: margin against the best non-neighbour; neighbours form one cluster. Privacy: no new data kept |
| `neighbour_expansion` | `false` | v2.1: on a literal hit, score that node's 1-hop neighbours and admit at most one, instead of skipping L2. Privacy: no new data kept; logs gain a scope field only |
| `session_focus` | `false` | v2.1: short or pronoun messages search only the last 3 recalled nodes and their neighbours. Privacy: node names held in RAM per session, never on disk or in the log, cleared when the gate closes, on reset or rewind |
| `query_concat_previous` | `false` | v2.1: embed a message shorter than `semantic_min_words` together with the previous owner message. Privacy: the previous message is held in RAM per session only while the key is on, never on disk or in the log, cleared with the focus |
| `banglish_skeleton` | `false` | v2.1: match names by spelling skeleton (5+ letters, ambiguity rule) and split glued case suffixes. Privacy: no new data kept; logs gain counts only |
| `gloss_file` | `""` | v2.1: gloss lexicon appended to the embedded query; empty = off; relative paths are read from `~/.hermes`. Privacy: read locally; its words and path are never logged |

`min_score`, `exact_boost`, `min_terms` and `relative_cutoff` are 1.x keys. They are still accepted and ignored.

All v2.1 keys default to off (2.0 behaviour). Each was scored on the maintainer's dev split and none improved
recall beyond noise; see [Measured results and what did not help](#measured-results-and-what-did-not-help).
Check any key on your own data with the eval before turning it on.

The cutoff and margin defaults were calibrated on the maintainer's data. Re-check them on yours (see
[Run the eval on your own data](#run-the-eval-on-your-own-data)).

## Graph format

One JSON file:

```json
{
  "nodes": {
    "Sam Ortiz": {
      "type": "person",
      "aliases": ["Sammy"],
      "notes": ["2026-02-11: Goes rock climbing with me every Sunday morning at Pinecrest.",
                "2026-05-20: Works at a fintech startup as a backend engineer."]
    },
    "Climbing": {"type": "interest", "aliases": [], "notes": ["2026-02-11: Bouldering grade around V3."]}
  },
  "edges": [{"a": "Sam Ortiz", "rel": "does", "b": "Climbing"}]
}
```

- `nodes`: object keyed by node name. `type` is free text; `person` enables the first-name rule. `aliases` and
  `notes` are string lists.
- Notes are expected to start with a `YYYY-MM-DD:` date. The newest notes come first in the injected line and in
  the embedded chunks.
- `edges`: optional list of `{"a", "rel", "b"}`. They appear in the node's line and its semantic card.
- Other fields (`circles`, `tags`, `phone`, ...) are ignored.

`eval/fixtures/graph.json` is a complete synthetic example with 25 nodes.

### Temporal notes (2.2.0)

A note can be a plain string or an object that records when a fact stopped being true. This lets a correction
replace the wrong fact instead of sitting next to it.

```json
{
  "id": "1a2b3c4d",
  "text": "GitHub handle is tquill-old",
  "recorded": "2025-03-10",
  "valid_from": "2025-03-01",
  "valid_to": "2025-04-01",
  "superseded_by": "9f8e7d6c",
  "source": "chat"
}
```

Only `id` and `text` are required. `recorded` is the date the note was written; `valid_from` and `valid_to` bound
when the fact held; `superseded_by` is the id of the note that replaces it; `source` is free text.

- **Current.** A note is current when it has no `superseded_by` and `valid_to` is empty or later than today. A
  fact that ends today is no longer current. A malformed date counts as absent. An object with missing or blank
  `text` is never current.
- **Only current notes are used.** Superseded or ended notes are never injected, never embedded, and never
  counted in rare-term statistics. A message that restates an ended fact does not recall the node through it.
- **String notes are unchanged.** A `"YYYY-MM-DD: fact"` string is always current and behaves exactly as in 2.1.
  A graph with only string notes produces byte-identical output to 2.1, and string and object notes can be mixed.
- **Display.** An object note is shown as `RECORDED: text`, plus ` (since D)` when `valid_from` differs from
  `recorded`, plus ` (until D)` when `valid_to` is set.
- **Expiry reparse.** The plugin remembers the earliest future `valid_to`. When today reaches that date it
  re-reads the graph even though the file has not changed, the note drops out, and the semantic index rebuilds
  without it. A graph with no future `valid_to`, including every string-only graph, is never re-read unless the
  file changes.

The plugin only reads the graph. A tool to manage notes is up to the integrator. To supersede a note, write the
replacement and set the old note's `superseded_by` and `valid_to`:

```json
[
  {"id": "1a2b3c4d", "text": "GitHub handle is tquill-old", "recorded": "2025-03-10",
   "valid_to": "2025-04-01", "superseded_by": "9f8e7d6c"},
  {"id": "9f8e7d6c", "text": "GitHub handle is tquill", "recorded": "2025-04-01", "source": "chat"}
]
```

To end a fact without a replacement, set only `valid_to`. Install 2.2.0 before writing any object note: 2.1 and
earlier silently skip object notes, so those facts would disappear from recall.

## Results

The 2.0 results below were measured on the maintainer's first eval set: 130 real chat messages, 78 of which are
everyday noise that should recall nothing. This set is private and not published. It turned out to be too small
to detect changes of a few points; the larger 2.1 set is described in
[Measured results and what did not help](#measured-results-and-what-did-not-help).

| | precision | recall | silent on noise | notes injected per message |
|---|---|---|---|---|
| 1.x (FTS/BM25) | 0.21 | 0.85 | 23% | 2.2 |
| 2.0 (literal + semantic) | 0.91 | 0.70 | 99% | 0.42 |

Query embedding latency on the same run: p50 4 ms, p95 12 ms.

2.0 trades some recall for far fewer wrong or irrelevant notes. It stays silent on almost all messages that are
not about anyone or anything in the graph.

### Run the eval on your own data

`eval/run_eval.py` scores the literal layer, the semantic layer and both combined. It prints node names, scores and
counts only, never message text.

1. Write a JSONL file of real messages, one `{"message": "...", "expected": ["Node name", ...]}` per line. Aim for
   at least 100 rows, with at least half of them noise (`"expected": []`). Keep it out of version control; the
   `private-eval/` directory is git-ignored for this.
2. Start the sidecar (installed, or by hand:
   `python -I sidecar/sarathi_embed/server.py --socket run/embed.sock --cache-dir sidecar/models --log logs/embed.log --offline`).
3. Run:

   ```sh
   .venv/bin/python -I eval/run_eval.py --graph ~/notes/graph.json --cases private-eval/cases.jsonl \
       --config ~/.hermes/sarathi-graph.json --socket ~/.hermes/run/sarathi-embed.sock --sweep --quiet
   ```

   - `--config` runs your live config through the provider's own coercion, so the eval matches production. An
     explicit flag such as `--cutoff` still overrides it.
   - `--sweep` tries cutoffs 0.60 to 0.92 in steps of 0.01 and margins 0 to 0.10 in steps of 0.02, on the dev
     split only. It recommends the setting with the highest semantic recall where semantic precision is at least
     0.90 and the layer fires on at most 5% of noise. If no setting qualifies, it recommends
     `"layers": "literal"`. `--sweep-range LO:HI` changes the cutoff range (step 0.01, `0.0 <= LO < HI <= 1.0`);
     `--sweep-range 0.30:0.95` gives the wide sweep, useful when comparing embedding models whose similarity
     scores sit on other scales.
4. Put the recommended `semantic_cutoff` and `semantic_margin` (or `layers`) into `~/.hermes/sarathi-graph.json`.
   Re-run after the graph grows a lot. Note that the config accepts `semantic_cutoff` only in 0.5-0.99 and clamps
   other values, so a recommended cutoff below 0.50 cannot be used as is.

Other options:

- v2.1 keys come from `--config` like every other key, and each has a flag that overrides it: `--note-level`,
  `--confirm-cutoff X`, `--margin-graph-aware`, `--neighbour-expansion`, `--session-focus`,
  `--query-concat-previous`, `--banglish-skeleton`, `--gloss-file PATH` (boolean flags also take a `--no-` form).
  `--session-focus` and `--query-concat-previous` need `--session`, because they carry state from one row to the
  next in file order.
- `--sweep-confirm` sweeps `semantic_confirm_cutoff` over 0 (off) and 0.55 up to the cutoff, with everything else
  as configured, and recommends the band with the highest semantic recall at semantic precision 0.90 or better and
  noise fires of 5% or less. Like `--sweep`, it runs on the dev split only.
- The eval now runs the provider's own pipeline (`plugin/recall.py`), so a key behaves the same in the eval and in
  production. The config's `layers` key is still ignored by the eval: the semantic layer is on with `--socket`
  or `--stub-embedder` and off with `--no-semantic`. The JSON output carries each case's result layers and the
  v2.1 keys under `params`.
- `--stub-embedder` or `--no-semantic` run without a sidecar.
- `--session` simulates one session with dedup.
- `--tag` evaluates a subset of rows (matches `tag` or any of `tags`).
- `--json OUT` writes the full result to a file, with per-case outcomes keyed by case id.
- `--baseline DIR` also scores a copy of the 1.x plugin.

### Eval v2: dev/holdout split, intervals, paired comparison

Case rows may carry these optional fields. Files in the 2.0 format still load unchanged.

| field | meaning |
|---|---|
| `tags` | list of tags; `tag` still works and is the primary tag when present |
| `id` | stable case id; if absent it is derived from a hash of the message (never the text itself) |
| `expected_note` | a substring that the injected text for an expected node should contain |

The split exists to keep the reported numbers honest. **Tune recall on dev only. Run holdout once per release
decision**, after all tuning is done, and do not change anything because of what holdout shows. Repeated looks
at holdout turn it into a second dev set.

Workflow:

1. Split once: `python -I eval/split.py --cases private-eval/cases.jsonl`. This writes
   `private-eval/cases.split.json` (ids only, mode 0600). About 60% of each primary tag goes to dev and 40% to
   holdout, by a hash of the case id. Re-running after adding cases keeps every existing assignment. `--check`
   reports whether the split file covers every case without writing; `--rebuild` discards old assignments.
2. Tune on dev: `run_eval.py ... --sweep` (`--split dev` is the default; `--sweep` is refused on any other split).
3. Check holdout once, at the end: `run_eval.py ... --split holdout`. Runs that include holdout print
   `HOLDOUT: do not tune on this`. `--split all` also prints the dev minus holdout gap.
4. Compare two configurations case by case:
   `python -I eval/compare.py before.json after.json` reports wins, losses and ties per tag and a two-sided exact
   sign test p-value (ties dropped). Both inputs are `run_eval.py --json` outputs; cases are paired by id.
   `--metric` picks `errors` (default, fp + fn), `fp`, `fn` or `note`; `--layer` picks the layer (default
   `combined`); `--list` prints the ids of the cases won and lost.

Every run also prints:

- seeded bootstrap 95% intervals (2000 resamples) for precision, recall and silence. Read them before trusting
  a difference: if two runs' intervals overlap widely, the difference may be noise. Use `compare.py` for a
  paired test;
- a per-tag table (n, precision, recall, silence on noise rows) for the combined layer. A case counts under each
  of its tags;
- for rows with `expected_note`, the share where that note text was actually injected. The eval scores the
  exact lines the provider pipeline returns (`note_hit_lines` in `eval/inject_adapter.py`); the text is used only
  for the substring test and is never printed or written.

To build a cases file, `eval/label.py` walks a capture file one message at a time on your terminal and records
y/n/skip, expected node names and tags. It refuses to run when stdout is not a terminal (override with
`--allow-non-tty`), and its outputs are mode 0600. With `--graph`, names are checked against the graph. The
plugin has no capture code; `eval/capture_template.md` records the opt-in design (off by default, owner-only after
the gate, local file only, never logged) for anyone who builds it.

## Measured results and what did not help

These numbers come from one person's private set and will differ elsewhere. The eval tooling is the reusable
part; run it on your own data before changing a default.

**The eval set.** 510 messages from one owner's private chat: 411 noise and 99 with expected nodes. It is split
60/40 into dev and holdout by hash, stratified by tag. The labels are the owner's. The set is not published.

**Baseline.** Version 2.0 defaults on this set, before any graph changes:

| | value | 95% interval |
|---|---|---|
| precision | 0.77 | 0.68 to 0.85 |
| recall | 0.62 | 0.54 to 0.70 |
| silence on noise | 0.97 | |

The earlier 130-message set (see [Results](#results)) had 52 positives. Its recall of 0.69 had a 95% interval
of 0.59 to 0.80, too wide to detect a 5-point change. That is why eval v2 adds intervals, a larger set and a
holdout.

**Embedding models did not matter.** Eleven models were compared on the dev split only, each with its own cutoff
and margin sweep: bge-small, bge-base, bge-large, gte-base, snowflake-arctic-embed-m with and without the
retrieval prefix, mxbai-embed-large with and without it, paraphrase-multilingual-mpnet-base-v2,
multilingual-e5-small and jina-embeddings-v2-base-en. At precision 0.80 and noise fires under 4%, every model
reached combined recall between 0.59 and 0.64, within noise of each other. Model choice is not the lever, and
bge-small stays the default.

**The v2.1 pipeline keys did not help.** `note_level`, `semantic_confirm_cutoff`, `margin_graph_aware`,
`neighbour_expansion` and `banglish_skeleton` were each scored on the dev split. None changed recall beyond
noise.

- A paired sign test of `neighbour_expansion` against the default gave 2 wins, 3 losses and 301 ties
  (p = 1.0).
- A confirm band of 0.64 to 0.68 added false positives and no recall: silence on noise fell from 0.98 to between
  0.92 and 0.96.
- `session_focus` and `query_concat_previous` could not be evaluated offline, because the eval rows are not
  replayable conversations.

All new keys therefore default to off. They are provided as opt-in building blocks.

**What did help: better graph content.** Adding the owner's own phrasings as aliases to graph nodes (for
example the casual name for a hobby on the node that holds its formal name) raised recall. With 7 nodes enriched from dev-split misses:

| | before | after |
|---|---|---|
| combined recall, full set | 0.62 | 0.69 |
| recall, holdout | 0.60 | 0.66 |
| precision, holdout | 0.80 | 0.84 |
| silence on noise, holdout | 0.96 | 0.96 |

A manual review of the dev misses found that roughly a third were over-demanding labels, a third needed the
previous message, and a third needed phrasings the graph lacked. The lesson: graph content and labels limit
recall more than ranking does. If recall is low on your data, look at the misses and add aliases or notes before
changing models or turning on pipeline keys.

**Temporal notes.** On the maintainer's private set, applying supersessions to 4 nodes with stale corrections gave
3 wins and 0 losses on the dev split. With no note superseded the output is identical (0 differences on 306 dev
cases).

## Cost

- **Model calls:** none. The plugin makes no network calls and uses zero LLM tokens.
- **Embeddings:** computed by the sidecar, which runs locally on the CPU (about 4 ms per message) over a unix
  socket. They use no API and no tokens.
- **What it does add:** the recalled text, injected into the user's turn.
  - The block is capped by `max_chars`: 1200 characters by default, roughly 300 tokens.
  - On the 2.0 eval (130 messages) it averaged 0.42 notes per message, and most messages got nothing.
  - The 1.x BM25 version injected about 2.2 notes on almost every message.
  - Injected text stays in the conversation history, so later turns re-read it. Usually that is from the prompt
    cache, at the cached-token rate.
- **Frequency:** recall runs once per user turn, in allowed sessions only. Denied sessions cost nothing.
- **Measure your own:** every `recall` log line carries `chars`, the size of the injected block.

## Sidecar resource use

Measured on an Apple Silicon MacBook (fastembed 0.9.1, onnxruntime 1.32.0, Python 3.12, 2 threads) with
`sidecar/bench.py` and `eval/run_eval.py --socket`. Latencies are client round trips over the unix socket.

| | bge-small-en-v1.5 (default) |
|---|---|
| model on disk | 66 MB (quantized ONNX) |
| cold start (spawn to first ping, model cached) | 0.27 s |
| RSS after install, in normal use | about 160 MB |
| RSS in the synthetic benchmark (idle / after 1,000 passages) | 216 MB / 296 MB (peak about 325 MB) |
| query embed, benchmark (p50 / p95) | 2.75 / 2.94 ms |
| query embed, real messages (p50 / p95) | 4 / 12 ms |
| embedding 1,000 passages | 2.7 s |
| network sockets | none |

The sidecar runs one inference at a time. The plugin embeds note chunks in batches of 32, so a query that arrives
while the graph is being re-embedded waits about 85 ms at worst. Timeouts during a rebuild do not count toward the
circuit breaker.

The embedding cache lives at `~/.hermes/cache/sarathi-graph/emb-<model>.json`. It is rebuilt in the background
when the graph content changes, and pruned to the current chunks.

On the model choice: eleven embedding models were compared on the maintainer's dev split and none was clearly
better (see [Measured results and what did not help](#measured-results-and-what-did-not-help)), so the small,
fast bge-small stays the default. To switch models, change the sidecar `--model` (`install.sh --model ...`) and
`semantic_model` together, then re-run `--sweep`, because similarity scales differ between models. Note that
`intfloat/multilingual-e5-small` uses about 4 times the memory of bge-small.

## Troubleshooting

**The semantic layer never fires.** If the sidecar is down or misconfigured, recall quietly falls back to
literal-only. Check:

- `~/.hermes/logs/sarathi-graph.log`:
  - `semantic_state` events are logged on transitions: `building`, `ready`, `down`, `breaker_open`,
    `model_mismatch`.
  - each `recall` / `recall_empty` event has `semantic.status`. The values are `ok`, `off`, `literal_hit`,
    `full`, `short`, `notification`, `no_vectors`, `breaker_open`, `down`, `timeout`, `bad_response`, `error`
    and `model_mismatch`. With `neighbour_expansion` on, a literal hit gives `ok` with `scope: "neighbour"`
    instead of `literal_hit`.
- `launchctl print gui/$UID/ai.sarathi.embed` shows whether the agent is running.
- `~/.hermes/logs/sarathi-embed.log` and `~/.hermes/logs/sarathi-embed.launchd.log` hold the sidecar's own logs.
- `model_mismatch` means `semantic_model` differs from the model the sidecar was installed with.

**Nothing is recalled at all.** Look for `recall_denied` events in the log; the gate decided this chat is not the
owner's 1:1 chat. Check `owner_ids`, `owner_chat_ids` and `platforms`. Also check that `graph_path` exists and is
valid JSON (a bad graph file is logged and the last good copy is kept).

**A name does not match.** Short or common-word names need exact case. A first name shared by two people matches
neither; add an explicit alias.

**Too much or wrong semantic recall.** Raise `semantic_cutoff` or `semantic_margin`, calibrate with the eval, or
set `"layers": "literal"`.

**A message about something in the graph recalls nothing.** Usually the graph lacks the words you use for it.
Add your own phrasings as aliases or notes on that node. On the maintainer's data this raised recall more than any
model or pipeline change (see [Measured results and what did not help](#measured-results-and-what-did-not-help)).

## Undo / uninstall

1. Remove `memory.provider: sarathi-graph` from `~/.hermes/config.yaml` (or set another provider), then restart
   the gateway.
2. `rm -rf ~/.hermes/plugins/sarathi-graph ~/.hermes/sarathi-graph.json`
3. `sidecar/uninstall.sh` stops and removes the launchd agent, its venv and model, the socket and the embedding
   cache. Logs stay in `~/.hermes/logs/` until you delete them.

Your graph file is never modified, so there is nothing to restore.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). In short:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv pytest
.venv/bin/python -m pytest -q tests
.venv/bin/python -I eval/run_eval.py --graph eval/fixtures/graph.json --cases eval/fixtures/cases.jsonl --stub-embedder
```

The eval v2 tests (`tests/test_eval_v2.py`) use only `unittest`, so they also run without pytest:
`python3 -m unittest discover -s tests -p 'test_eval_v2.py'`.

Tests use a deterministic stub embedder and need no network or model. All fixtures are synthetic.

## License

MIT. See [LICENSE](LICENSE).
