"""The reset instant of a refused Anthropic plan window, for ``extract_api_error_context``.

``agent.provider_error_resets`` reads the same headers last, after Retry-After and the per-bucket
resets. A refused plan window reopens at its own reset, whatever a short Retry-After beside it says,
so this one is read first."""

from __future__ import annotations

import time
from typing import Any

from agent.credential_pool_timestamps import _parse_absolute_timestamp

_UNIFIED_RESET_PREFIX = "anthropic-ratelimit-unified-"
_UNIFIED_REJECTED = frozenset({"rejected", "limited"})


def set_reset_from_refused_plan_window(context: dict[str, Any], headers: Any) -> None:
    """Anthropic plan windows (F8). ``reset`` is an epoch or ISO instant, never a duration. A window's
    own reset counts only when that window refused, and the overall one only on an overall refusal."""
    if "reset_at" in context:
        return

    def _refused(prefix: str) -> bool:
        return str(headers.get(f"{_UNIFIED_RESET_PREFIX}{prefix}status") or "").strip().lower() in _UNIFIED_REJECTED

    names = (["reset"] if _refused("") else []) + [f"{w}-reset" for w in ("5h", "7d") if _refused(f"{w}-")]
    for name in names:
        absolute = _parse_absolute_timestamp(headers.get(f"{_UNIFIED_RESET_PREFIX}{name}"))
        if absolute is not None and absolute > time.time():
            context["reset_at"] = absolute
            return
