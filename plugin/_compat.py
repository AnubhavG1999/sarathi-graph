"""Import shim: real Hermes ABC when available, else a local stand-in (tests)."""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

try:
    from agent.memory_provider import MemoryProvider
except ImportError:
    MemoryProvider = None  # type: ignore[assignment,misc]
try:
    from agent.memory_provider import RecallStatus
except ImportError:
    @dataclass(frozen=True)
    class RecallStatus:  # type: ignore[no-redef]
        provider_label: str
        count: int
        glyph: str = "*"
try:
    from agent.memory_provider import is_trivial_prompt
except ImportError:
    _TRIVIAL = re.compile(
        r'^(yes|no|ok|okay|sure|thanks|thank you|y|n|yep|nope|yeah|nah|'
        r'hi|hey|hello|yo|sup|continue|go ahead|do it|proceed|got it|cool|nice|great|done|next|lgtm|k)'
        r'[\s!?.:;,"\'~‘’“”—–…()\[\]{}<>*&^%$#@!+=` ]*$',
        re.IGNORECASE,
    )

    def is_trivial_prompt(text: Optional[str]) -> bool:  # type: ignore[misc]
        stripped = (text or "").strip()
        if not stripped or stripped.startswith("/"):
            return True
        return bool(_TRIVIAL.match(stripped))

if MemoryProvider is None:
    class MemoryProvider(ABC):  # type: ignore[no-redef]
        @property
        @abstractmethod
        def name(self) -> str: ...

        @abstractmethod
        def is_available(self) -> bool: ...

        @abstractmethod
        def initialize(self, session_id: str, **kwargs: Any) -> None: ...

        def unavailable_reason(self) -> str:
            return ""

        def system_prompt_block(self) -> str:
            return ""

        def prefetch(self, query: str, *, session_id: str = "") -> str:
            return ""

        def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
            pass

        def recall_status(self) -> Optional[RecallStatus]:
            return None

        def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "",
                      messages: Optional[list] = None, turn_author: Optional[dict] = None) -> None:
            pass

        @abstractmethod
        def get_tool_schemas(self) -> list[dict[str, Any]]: ...

        def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
            raise NotImplementedError

        def shutdown(self) -> None:
            pass

        def on_turn_start(self, turn_number: int, message: str, **kwargs: Any) -> None:
            pass

        def identity_signature(self) -> dict[str, Any]:
            return {}

        def on_session_end(self, messages: list) -> None:
            pass

        def on_pre_compress(self, messages: list) -> str:
            return ""

        def on_session_switch(self, new_session_id: str, *, parent_session_id: str = "",
                              reset: bool = False, rewound: bool = False, **kwargs: Any) -> None:
            pass

        def get_config_schema(self) -> list[dict[str, Any]]:
            return []

        def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
            pass


__all__ = ["MemoryProvider", "RecallStatus", "is_trivial_prompt"]
