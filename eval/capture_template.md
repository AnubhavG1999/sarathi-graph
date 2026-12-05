# Opt-in message capture: design template

Status: design only. No capture code exists in `plugin/`, and this change does not add any. This file records
how capture should work if it is ever built, so that labelled eval data can come from real use without weakening
the privacy model in the README.

## Goal

Collect the owner's own messages, locally, so they can be labelled with `eval/label.py` into eval cases. Capture
feeds the eval only. It never changes what is recalled.

## Rules

1. **Off by default.** A single config key turns it on, for example `"eval_capture": false` in
   `~/.hermes/sarathi-graph.json`. A missing, invalid or unreadable value counts as off. A config reload can turn
   capture off at once. Turning it on takes effect from the next session.
2. **Owner only, after the gate.** Capture runs only after `gate.py` has allowed the turn (owner author, `primary`
   context, owner 1:1 chat). Denied turns, groups, subagents, cron, and messages that match `skip_patterns` are
   never captured.
3. **Local only.** One file, for example `~/.hermes/private-eval/capture.jsonl`. The directory is created `0700`,
   the file `0600`. There is no network, upload, sync or telemetry path.
4. **Message text only.** Each line is `{"message": "..."}`, optionally with a date (`YYYY-MM-DD`, no time of
   day). No note text, no recalled node names, no scores, no chat or user ids, no session ids.
5. **Never in logs.** The plugin log may record that capture is on and how many lines were written, never the
   text. Capture failures are logged by error type only.
6. **Bounded.** A size cap (for example 2 MB or 2,000 lines). When the cap is reached, capture stops and logs one
   `capture_full` event; it does not rotate or overwrite silently.
7. **Easy to delete.** Deleting the file is the whole cleanup. `sidecar/uninstall.sh` and the README "Undo"
   section should mention the file.
8. **Out of version control.** Keep the file under `private-eval/` (git-ignored) or outside the repo.

## Workflow

1. Turn capture on for a period (for example two weeks), then off.
2. Label the file offline on a terminal:

   ```sh
   python -I eval/label.py --capture ~/.hermes/private-eval/capture.jsonl \
       --out ~/.hermes/private-eval/cases.jsonl --graph ~/notes/graph.json
   ```

3. Split once, then keep the split file next to the cases (ids only):

   ```sh
   python -I eval/split.py --cases ~/.hermes/private-eval/cases.jsonl
   ```

4. Tune on dev only (`run_eval.py --split dev --sweep`), check holdout once per release decision
   (`run_eval.py --split holdout`), and compare runs with `eval/compare.py`.
5. Delete the capture file once it is labelled.

## Review checklist for a future implementation

- [ ] Default off, fail closed on any config problem.
- [ ] Runs strictly after the gate decision and after `skip_patterns`.
- [ ] File and directory modes checked on every open, not only on create.
- [ ] No text in any log line (add a test like `tests/test_eval.py::assert_no_text`).
- [ ] Size cap enforced; no rotation.
- [ ] README privacy section and uninstall steps updated.
