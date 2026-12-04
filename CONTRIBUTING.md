# Contributing

## Setup

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv pytest
```

The plugin uses only the standard library. Tests need only pytest. They use a deterministic stub embedder, so no
model download or sidecar is required.

## Run the tests

```sh
.venv/bin/python -m pytest -q tests
```

`tests/test_install_sh.py` runs `sidecar/install.sh` against a temporary HOME with launchctl and uv stubbed. It
needs zsh and is skipped without it.

## Run the eval

On the synthetic fixtures, without a sidecar:

```sh
.venv/bin/python -I eval/run_eval.py --graph eval/fixtures/graph.json --cases eval/fixtures/cases.jsonl --stub-embedder
```

With a real sidecar, pass `--socket PATH` instead of `--stub-embedder`. See README.md "Run the eval on your own
data". The stub's similarity scores are not on the same scale as a real model, so never tune thresholds against
the stub.

## Rules

- Fixtures and tests use synthetic data only. Never commit real messages, graphs or eval output; keep them in
  `private-eval/`, which is git-ignored.
- Logs and eval output may contain node names, scores and counts, never message or note text. Tests check this.
- `plugin/gate.py` is pinned by hash in `tests/test_gate.py`. A change to it is a security change: explain it in
  the pull request and update the pin in the same commit.
- Keep the plugin dependency-free (standard library only).
