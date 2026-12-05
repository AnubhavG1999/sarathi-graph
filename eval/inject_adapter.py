"""Note-level scoring helpers for the eval ("expected_note").

Since v2.1 the eval runs the provider's own pipeline (plugin/recall.py), which returns the exact lines that would
be injected, so `note_hit_lines` scores those directly. `note_hit` (rebuild the 2.0 lines from the provider's
`_line` and `_fit` helpers) is kept for callers of the 2.0 adapter.

The text handled here is used only for a substring test. It is never printed, logged or written.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence


def available(prov: Any) -> bool:
    return callable(getattr(prov, "_line", None)) and callable(getattr(prov, "_fit", None))


def injected_lines(prov: Any, nodes: Mapping[str, Any], picked: Sequence[str], cfg: Mapping[str, Any]
                   ) -> Dict[str, str]:
    """{node name: the 2.0 line injected for it} for the picked nodes that survive the character budget."""
    names = [n for n in picked if n in nodes]
    cap = int(cfg["max_chars_per_node"])
    lines: List[str] = [prov._line(nodes[n], cap) for n in names]
    fitted, _full = prov._fit(lines, int(cfg["max_chars"]))
    return {n: ln for n, ln in zip(names, fitted)}


def note_hit_lines(lines: Mapping[str, str], expected: Sequence[str], expected_note: Optional[str]
                   ) -> Optional[bool]:
    """True when the injected line of any expected node contains expected_note (case-insensitive).
    None when the case has no expected_note."""
    if not expected_note:
        return None
    want = expected_note.casefold()
    return any(want in lines[e].casefold() for e in expected if e in lines)


def note_hit(prov: Any, nodes: Mapping[str, Any], picked: Sequence[str], expected: Sequence[str],
             expected_note: Optional[str], cfg: Mapping[str, Any]) -> Optional[bool]:
    """2.0 form: rebuild the lines with the provider helpers, then score them like note_hit_lines."""
    if not expected_note or not available(prov):
        return None
    return note_hit_lines(injected_lines(prov, nodes, picked, cfg), expected, expected_note)
