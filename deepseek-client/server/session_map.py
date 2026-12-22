"""In-memory session map for incremental (prefix-deduplicated) turns.

DeepSeek threads conversation server-side via ``parent_message_id``, so a
follow-up request whose message array extends a previously seen prefix only
needs to send the new suffix. This module keys conversations by their stable
shape (tool names + system messages) and tracks the per-message content hashes
that were already flattened into a given upstream chat session.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

_TTL_SECONDS = 8 * 3600
_MAX_ENTRIES = 64


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def conversation_key(req: Any) -> str:
    """Stable key for a conversation shape: sorted tool names + system texts.

    Accepts a ``ChatCompletionRequest``-like object (``.tools`` entries with
    ``.function.name``, ``.messages`` entries with ``.role``/``.content``).
    Tool-bearing and tool-less requests key differently; content may be a
    string or a list of part dicts and is serialized canonically.
    """
    tool_names = sorted(t.function.name for t in (getattr(req, "tools", None) or []))
    system_msgs = [
        {"role": m.role, "content": m.content}
        for m in (getattr(req, "messages", None) or [])
        if getattr(m, "role", None) == "system"
    ]
    return _sha256(_canonical({"tools": tool_names, "system": system_msgs}))


def message_hash(msg: Any) -> str:
    """sha256 of the canonical JSON of one message's identity fields."""
    obj: Dict[str, Any] = {
        "role": getattr(msg, "role", None),
        "content": getattr(msg, "content", None),
    }
    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls is not None:
        obj["tool_calls"] = tool_calls
    tool_call_id = getattr(msg, "tool_call_id", None)
    if tool_call_id is not None:
        obj["tool_call_id"] = tool_call_id
    name = getattr(msg, "name", None)
    if name is not None:
        obj["name"] = name
    return _sha256(_canonical(obj))


class SessionStore:
    """Conversation key -> upstream session + stored message-hash prefix.

    All access is serialized by a single lock; expired entries are evicted
    lazily on ``find``/``store`` and the store is capped, dropping the entry
    with the oldest ``last_used``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: Dict[str, Dict[str, Any]] = {}

    def _expired(self, entry: Dict[str, Any], now: float) -> bool:
        return now - float(entry.get("last_used", 0.0)) > _TTL_SECONDS

    def find(
        self, key: str, msg_hashes: List[str]
    ) -> Optional[Tuple[Dict[str, Any], int]]:
        """Return ``(entry, n_prefix)`` when the stored hashes form an exact
        prefix of ``msg_hashes`` (and the request extends it), else ``None``.
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            now = time.time()
            if self._expired(entry, now):
                self._entries.pop(key, None)
                return None
            stored = entry.get("msg_hashes") or []
            if not stored or len(msg_hashes) < len(stored):
                return None
            for stored_h, req_h in zip(stored, msg_hashes):
                if stored_h != req_h:
                    return None
            n_prefix = len(stored)
            entry["last_used"] = now
            return entry, n_prefix

    def store(self, key: str, entry: Dict[str, Any]) -> None:
        with self._lock:
            now = time.time()
            expired = [
                k for k, v in self._entries.items() if self._expired(v, now)
            ]
            for k in expired:
                self._entries.pop(k, None)
            self._entries[key] = entry
            while len(self._entries) > _MAX_ENTRIES:
                oldest = min(
                    self._entries.items(),
                    key=lambda kv: float(kv[1].get("last_used", 0.0)),
                )[0]
                self._entries.pop(oldest, None)


SESSIONS = SessionStore()
