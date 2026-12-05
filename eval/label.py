"""Offline labelling helper: turn a capture file into eval cases, one message at a time.

    python -I eval/label.py --capture private-eval/capture.jsonl --out private-eval/cases.jsonl
                            [--graph ~/notes/graph.json] [--allow-non-tty]

The capture file is JSONL of {"message": str} (other keys ignored). For each message not yet labelled, the
message is shown on the terminal and you answer:

    y   it should recall something: then enter the expected node names (comma-separated) and tags
    n   noise, it should recall nothing: then enter tags (default "noise")
    s   skip: never written as a case; its id is remembered so it is not asked again
    q   quit (progress is saved after every answer)

With --graph, node names are checked against the graph (case-insensitive; aliases resolve to the node name) and
unknown names are asked again.

Privacy:
- Runs offline and uses only the standard library. Nothing is sent anywhere and nothing is logged.
- The message is printed to the terminal only. Unless --allow-non-tty is given, the tool refuses to run when stdout
  is not a terminal, so message text cannot end up in a pipe or a log file by accident.
- Outputs (the cases file and the "<out>.skipped" id list) are created with mode 0600, and an existing file is
  tightened to 0600. Progress and error lines carry ids and counts only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TextIO

HERE = Path(__file__).resolve().parent


def _cases_mod():
    if "sarathi_eval_cases" in sys.modules:
        return sys.modules["sarathi_eval_cases"]
    spec = importlib.util.spec_from_file_location("sarathi_eval_cases", HERE / "cases.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sarathi_eval_cases"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def open_private_append(path: Path) -> TextIO:
    """Append-mode text file created 0600; an existing file is chmod-ed to 0600 first."""
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.fchmod(fd, 0o600)
    return os.fdopen(fd, "a", encoding="utf-8")


def read_capture(path: Path) -> List[str]:
    out = []
    with open(path, encoding="utf-8") as f:
        for i, ln in enumerate(f, 1):
            ln = ln.strip()
            if not ln:
                continue
            try:
                d = json.loads(ln)
            except json.JSONDecodeError:
                raise ValueError(f"capture line {i}: not valid JSON") from None
            if not isinstance(d, dict) or not isinstance(d.get("message"), str):
                raise ValueError(f"capture line {i}: needs a string 'message'")
            if d["message"].strip():
                out.append(d["message"])
    return out


def done_ids(out_path: Path, skipped_path: Path) -> set:
    ids = set()
    if out_path.exists():
        ids |= {c["id"] for c in _cases_mod().load_cases(out_path)}
    if skipped_path.exists():
        ids |= {ln.strip() for ln in skipped_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    return ids


def graph_names(path: Optional[Path]) -> Optional[Dict[str, str]]:
    """casefolded name or alias -> node name; None without a graph."""
    if path is None:
        return None
    g = json.loads(path.read_text(encoding="utf-8"))
    nodes = g.get("nodes", {}) if isinstance(g, dict) else {}
    names: Dict[str, str] = {}
    for name, n in nodes.items():
        names.setdefault(str(name).casefold(), str(name))
    for name, n in nodes.items():
        for al in (n.get("aliases") or []) if isinstance(n, dict) else []:
            names.setdefault(str(al).casefold(), str(name))
    return names


def _split_csv(s: str) -> List[str]:
    out: List[str] = []
    for x in s.split(","):
        x = x.strip()
        if x and x not in out:
            out.append(x)
    return out


def label(messages: List[str], out_path: Path, *, names: Optional[Dict[str, str]] = None,
          ask: Callable[[str], str] = input, show: TextIO = sys.stdout) -> Dict[str, int]:
    """Interactive loop. `ask` reads one answer (prompt shown by it); `show` receives the message and prompts.
    Returns counts {"yes", "no", "skip", "already", "left"}."""
    cm = _cases_mod()
    skipped_path = out_path.with_name(out_path.name + ".skipped")
    seen = done_ids(out_path, skipped_path)
    counts = {"yes": 0, "no": 0, "skip": 0, "already": 0, "left": 0}
    pending = []
    taken: Dict[str, int] = {}
    for m in messages:
        base = cm.derive_id(m)
        k = taken.get(base, 0) + 1
        taken[base] = k
        cid = base if k == 1 else f"{base}~{k}"
        if cid in seen:
            counts["already"] += 1
        else:
            pending.append((cid, m))
    total = len(pending)
    for i, (cid, msg) in enumerate(pending, 1):
        show.write(f"\n[{i}/{total}] id={cid}\n{msg}\n")
        show.flush()
        while True:
            ans = ask("relevant? [y]es / [n]o (noise) / [s]kip / [q]uit: ").strip().lower()
            if ans in ("y", "n", "s", "q", "yes", "no", "skip", "quit"):
                break
        ans = ans[0]
        if ans == "q":
            counts["left"] = total - i + 1
            return counts
        if ans == "s":
            with open_private_append(skipped_path) as f:
                f.write(cid + "\n")
            counts["skip"] += 1
            continue
        expected: List[str] = []
        if ans == "y":
            while True:
                raw = _split_csv(ask("expected node names (comma-separated): "))
                if not raw:
                    show.write("at least one node name is needed for 'y' (answer n for noise)\n")
                    continue
                if names is None:
                    expected = raw
                    break
                unknown = [x for x in raw if x.casefold() not in names]
                if unknown:
                    show.write(f"not in the graph: {unknown}\n")
                    continue
                expected = []
                for x in raw:
                    if names[x.casefold()] not in expected:
                        expected.append(names[x.casefold()])
                break
        default_tag = "noise" if ans == "n" else "untagged"
        tags = _split_csv(ask(f"tags (comma-separated, default {default_tag}): ")) or [default_tag]
        row: Dict[str, Any] = {"id": cid, "message": msg, "expected": expected, "tag": tags[0]}
        if len(tags) > 1:
            row["tags"] = tags
        with open_private_append(out_path) as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts["yes" if ans == "y" else "no"] += 1
    return counts


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", required=True, help="JSONL of {\"message\": ...}")
    ap.add_argument("--out", required=True, help="cases JSONL to append to (created 0600)")
    ap.add_argument("--graph", default="", help="graph JSON, to check node names")
    ap.add_argument("--allow-non-tty", action="store_true", help="run even when stdout is not a terminal")
    a = ap.parse_args(argv)
    if not a.allow_non_tty and not (sys.stdout.isatty() and sys.stdin.isatty()):
        print("error: label.py shows message text, so it runs only on an interactive terminal "
              "(use --allow-non-tty to override)", file=sys.stderr)
        return 2
    try:
        messages = read_capture(Path(a.capture).expanduser())
        names = graph_names(Path(a.graph).expanduser()) if a.graph else None
    except (OSError, ValueError) as e:
        print(f"error: {e if isinstance(e, ValueError) else type(e).__name__}", file=sys.stderr)
        return 2
    try:
        counts = label(messages, Path(a.out).expanduser(), names=names)
    except (KeyboardInterrupt, EOFError):
        print("\n# stopped; answers so far are saved", file=sys.stderr)
        return 130
    print(f"\n# labelled yes={counts['yes']} no={counts['no']} skipped={counts['skip']} "
          f"already_done={counts['already']} left={counts['left']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
