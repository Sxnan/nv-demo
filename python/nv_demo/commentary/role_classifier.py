"""Recommend ROLE for a segment based on (N, N+1) frame_descriptions densities.

ROLE 在 lookahead 架构下决定 commentary_agent 如何分配叙事：
  - ROLE_EVENT: N 自身有事件，按现有事件叙述
  - ROLE_BUILDUP: N 平淡 + N+1 有事件，做铺垫（不剧透 N+1 结果）
  - ROLE_TRANSITION: N 晚段事件 + N+1 早段事件，跨段过渡
  - ROLE_REPLAY: N 主导是 replay/celebration，用过去时
  - ROLE_QUIET: 两段都平淡，几乎不输出

LLM 拿这个作为推荐 hint，可在输出中覆盖。
"""
from __future__ import annotations

from typing import Any


ROLE_BUILDUP = "铺垫段"
ROLE_EVENT = "事件段"
ROLE_TRANSITION = "跨段过渡"
ROLE_REPLAY = "回顾段"
ROLE_QUIET = "平淡段"

ALL_ROLES = (ROLE_BUILDUP, ROLE_EVENT, ROLE_TRANSITION, ROLE_REPLAY, ROLE_QUIET)


def _has_events(fds: list[dict[str, Any]] | None) -> bool:
    if not fds:
        return False
    return any(fd.get("event_type") for fd in fds)


def _replay_dominant(fds: list[dict[str, Any]] | None) -> bool:
    """≥50% frames have scene_type in {replay, celebration, stats_overlay}."""
    if not fds:
        return False
    replay_kinds = {"replay", "celebration", "stats_overlay"}
    n_replay = sum(1 for fd in fds if fd.get("scene_type") in replay_kinds)
    return n_replay >= max(1, len(fds) // 2)


def _max_offset(fds: list[dict[str, Any]] | None) -> int:
    if not fds:
        return 0
    return max((fd.get("offset_ms") or 0) for fd in fds)


def _events_in_late_segment(fds: list[dict[str, Any]]) -> bool:
    """≥1 event in the last 40% of the segment (by offset)."""
    if not fds:
        return False
    max_off = _max_offset(fds)
    threshold = max_off * 0.6
    return any(fd.get("event_type") and (fd.get("offset_ms") or 0) >= threshold
               for fd in fds)


def _events_in_early_segment(fds: list[dict[str, Any]]) -> bool:
    """≥1 event in the first 30% of the segment (by offset)."""
    if not fds:
        return False
    max_off = _max_offset(fds)
    threshold = max_off * 0.3
    return any(fd.get("event_type") and (fd.get("offset_ms") or 0) <= threshold
               for fd in fds)


def classify_recommended_role(
    current_fds: list[dict[str, Any]] | None,
    next_fds: list[dict[str, Any]] | None,
) -> str:
    """Return the recommended ROLE label.

    Priority order:
      1. REPLAY    — N 主导 replay/celebration
      2. TRANSITION — N 晚段事件 + N+1 早段事件
      3. EVENT     — N 自身有事件
      4. BUILDUP   — N 平淡 + N+1 有事件
      5. QUIET     — 都平淡（fallback）
    """
    if _replay_dominant(current_fds):
        return ROLE_REPLAY

    n_has_event = _has_events(current_fds)
    nx_has_event = _has_events(next_fds)

    if n_has_event and nx_has_event:
        if _events_in_late_segment(current_fds or []) and _events_in_early_segment(next_fds or []):
            return ROLE_TRANSITION

    if n_has_event:
        return ROLE_EVENT

    if nx_has_event:
        return ROLE_BUILDUP

    return ROLE_QUIET
