# sarathi-graph

A read-only [Hermes](https://github.com/NousResearch/hermes-agent) memory provider. On each of the owner's own
messages it looks up the people, places, projects and decisions the message refers to in a JSON knowledge graph,
and injects their notes into the owner's turn. It never writes to the graph, has no tools, adds nothing to the
system prompt, and stays silent in every chat that is not the owner's own 1:1 conversation.

## Contents

- [How recall works](#how-recall-works)
- [Privacy model](#privacy-model)
- [Requirements](#requirements)
- [Install](#install)
- [Graph format](#graph-format)
- [Results](#results)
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

## Requirements

- Hermes with memory-provider plugins (`memory.provider` in `~/.hermes/config.yaml`).
- Python 3.12. The plugin uses only the standard library.
- For the semantic layer: macOS (the sidecar runs as a launchd agent and `install.sh` is a zsh script), about
  70 MB of disk for the model and about 160 MB of RAM. [uv](https://github.com/astral-sh/uv) is optional; without
  it, `install.sh` uses `python3.12 -m venv` and pip.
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
| `semantic_max_notes` | 12 | most recent notes embedded per node (1-50) |
| `skip_patterns` | system / cron / notification prefixes | regex list; a match skips both layers; invalid regexes are dropped and logged once |
| `reinject_on_change` | `false` | re-inject a node in the same session when its notes change |
| `show_indicator` | `false` | show the "recalled N memories" indicator in chat |

`min_score`, `exact_boost`, `min_terms` and `relative_cutoff` are 1.x keys. They are still accepted and ignored.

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

## Results

Results were measured on the maintainer's own data: 130 real chat messages, 78 of which are everyday noise that
should recall nothing. This set is private and not published.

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
   - `--sweep` tries cutoffs 0.60-0.92 and margins 0-0.10. It recommends the setting with the highest semantic
     recall where semantic precision is at least 0.90 and the layer fires on at most 5% of noise. If no setting
     qualifies, it recommends `"layers": "literal"`.
4. Put the recommended `semantic_cutoff` and `semantic_margin` (or `layers`) into `~/.hermes/sarathi-graph.json`.
   Re-run after the graph grows a lot.

Other options:

- `--stub-embedder` or `--no-semantic` run without a sidecar.
- `--session` simulates one session with dedup.
- `--tag` evaluates a subset of rows.
- `--json OUT` writes the full result to a file.
- `--baseline DIR` also scores a copy of the 1.x plugin.

## Cost

- **Model calls:** none of its own. The plugin never calls an LLM.
- **Embeddings:** run locally on the CPU, about 4 ms per message. They use no API tokens.
- **What it does add:** the recalled text, injected into the user's turn.
  - The block is capped by `max_chars`: 1200 characters by default, roughly 300 tokens.
  - On the eval it averaged 0.42 notes per message, and most messages got nothing.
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

On the model choice: `intfloat/multilingual-e5-small` was also tested. It was not clearly better, including on
Banglish messages, and it uses about 4 times the memory, so bge-small is the default. To switch models, change the
sidecar `--model` (`install.sh --model ...`) and `semantic_model` together.

## Troubleshooting

**The semantic layer never fires.** If the sidecar is down or misconfigured, recall quietly falls back to
literal-only. Check:

- `~/.hermes/logs/sarathi-graph.log`:
  - `semantic_state` events are logged on transitions: `building`, `ready`, `down`, `breaker_open`,
    `model_mismatch`.
  - each `recall` / `recall_empty` event has `semantic.status`. The values are `ok`, `off`, `literal_hit`,
    `full`, `short`, `notification`, `no_vectors`, `breaker_open`, `down`, `timeout`, `bad_response`, `error`
    and `model_mismatch`.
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

Tests use a deterministic stub embedder and need no network or model. All fixtures are synthetic.

## License

MIT. See [LICENSE](LICENSE).
