"""Owner gate. Fail closed."""
from __future__ import annotations

import re
from typing import Any, Mapping, Optional

_GROUP = {"g.us", "broadcast", "newsletter"}
_PHONE = {"", "s.whatsapp.net", "c.us"}
_LOCAL = re.compile(r"^\+?[\d\s\-().]+$", re.ASCII)
_DM_TYPES = {"dm", "direct", "private", "individual", "user"}
_DEVICE = re.compile(r":\d+(?=@)")
DEFAULT_PLATFORMS = ("whatsapp",)


def normalize_id(raw: Any) -> tuple[str, Optional[str], bool]:
    if not isinstance(raw, str):  # ints, lists, objects: never an identity
        return ("", None, False)
    s = raw.strip().lower()
    if s.startswith("whatsapp:"):
        s = s[len("whatsapp:"):].strip()
    if not s:
        return ("", None, False)
    local, _, domain = s.partition("@")
    local = re.sub(r":\d+$", "", local)
    is_group = domain in _GROUP
    digits = None
    if domain in _PHONE and _LOCAL.match(local):
        d = re.sub(r"\D", "", local)
        if len(d) >= 7:
            digits = d
    norm = local if domain in _PHONE else s
    if domain not in _PHONE:
        norm = f"{local}@{domain}"  # device suffix never part of identity
    return (norm, digits, is_group)


def ids_match(a: Any, b: Any) -> bool:
    na, da, ga = normalize_id(a)
    nb, db, gb = normalize_id(b)
    if not na or not nb or ga or gb:
        return False
    return na == nb or (da is not None and da == db)


def is_owner(owner_ids: list[str], uid: Any) -> bool:
    return any(ids_match(o, uid) for o in owner_ids)


def _platforms(cfg: Mapping[str, Any]) -> list[str]:
    p = cfg.get("platforms", DEFAULT_PLATFORMS)
    if isinstance(p, str):
        p = p.split(",")
    return [x.strip().lower() for x in (p or []) if isinstance(x, str) and x.strip()]


def _is_group_marker(v: Any) -> bool:
    if not isinstance(v, str):
        return False
    s = _DEVICE.sub("", v.strip().lower())
    return normalize_id(s)[2] or ":group:" in s or s.endswith(("@g.us", "@broadcast", "@newsletter"))


def _peer_key(platform: str, key: Any) -> Optional[str]:
    """Peer of an `agent:<x>:<platform>:dm:<peer>` session key (device suffix stripped), else None."""
    if not isinstance(key, str):
        return None
    m = re.match(rf"^agent:[^:]+:{re.escape(platform)}:dm:(.+)$", key.strip().lower())
    if not m:
        return None
    peer = _DEVICE.sub("", m.group(1))  # device suffix, e.g. 123:45@lid
    return peer if ":" not in peer else None


def direct_chat(platform: str, kw: Mapping[str, Any]) -> bool:
    """Positive proof of a 1:1 chat; no proof means no."""
    for k in ("chat_id", "gateway_session_key"):
        if _is_group_marker(kw.get(k)):
            return False
    ct = kw.get("chat_type")
    if ct not in (None, ""):
        return isinstance(ct, str) and ct.strip().lower() in _DM_TYPES
    return _peer_key(platform, kw.get("gateway_session_key")) is not None


def _chat_ok(owner_chats: list[str], kw: Mapping[str, Any], platform: str) -> bool:
    """With owner_chat_ids set, chat_id AND the session-key peer must both be one of them."""
    if not owner_chats:
        return True
    peer = _peer_key(platform, kw.get("gateway_session_key"))
    return bool(peer) and is_owner(owner_chats, kw.get("chat_id")) and is_owner(owner_chats, peer)


def owner_allowed(cfg: Mapping[str, Any], kw: Mapping[str, Any], author_seen_non_owner: bool = False) -> bool:
    try:
        if not cfg.get("enabled", True):
            return False
        owners = [o for o in (cfg.get("owner_ids") or []) if normalize_id(o)[0]]
        if not owners:
            return False
        platform = kw.get("platform")
        if not isinstance(platform, str) or platform.strip().lower() not in _platforms(cfg):
            return False
        platform = platform.strip().lower()
        if kw.get("agent_context") != "primary":  # missing counts as denied
            return False
        if not direct_chat(platform, kw):
            return False
        owner_chats = [o for o in (cfg.get("owner_chat_ids") or []) if normalize_id(o)[0]]
        if not _chat_ok(owner_chats, kw, platform):
            return False
        ids = [i for i in (kw.get("user_id"), kw.get("user_id_alt")) if normalize_id(i)[0]]
        if not ids or any(normalize_id(i)[2] for i in ids):
            return False
        if not all(is_owner(owners, i) for i in ids):  # every present id must be the owner
            return False
        return not author_seen_non_owner
    except Exception:
        return False


def explain(cfg: Mapping[str, Any], kw: Mapping[str, Any], author_seen_non_owner: bool = False) -> str:
    """Name of the first failing check, or 'ok'. For LOGGING ONLY; owner_allowed() decides."""
    try:
        if not cfg.get("enabled", True):
            return "disabled"
        owners = [o for o in (cfg.get("owner_ids") or []) if normalize_id(o)[0]]
        if not owners:
            return "no_owner_ids"
        platform = kw.get("platform")
        if not isinstance(platform, str) or platform.strip().lower() not in _platforms(cfg):
            return "platform"
        platform = platform.strip().lower()
        if kw.get("agent_context") != "primary":
            return "agent_context"
        if not direct_chat(platform, kw):
            return "not_direct_chat"
        owner_chats = [o for o in (cfg.get("owner_chat_ids") or []) if normalize_id(o)[0]]
        if not _chat_ok(owner_chats, kw, platform):
            return "chat_pin"
        ids = [i for i in (kw.get("user_id"), kw.get("user_id_alt")) if normalize_id(i)[0]]
        if not ids or any(normalize_id(i)[2] for i in ids) or not all(is_owner(owners, i) for i in ids):
            return "identity"
        return "author_non_owner" if author_seen_non_owner else "ok"
    except Exception:
        return "error"
