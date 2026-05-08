"""Helpers for summarizing frame_descriptions into rolling-window context."""
from __future__ import annotations

from typing import Any


def select_top_event_frames(
    frame_descriptions: list[dict[str, Any]],
    k: int,
) -> list[dict[str, Any]]:
    """Pick up to k frames from a segment's frame_descriptions.

    Strategy: prefer frames with non-empty event_type. If fewer than k events
    exist, fill the remainder with non-event frames spaced evenly across the
    segment (by index). Output preserves input order (by frame_seq).
    """
    if not frame_descriptions:
        return []
    if len(frame_descriptions) <= k:
        return list(frame_descriptions)

    event_indices = [
        i for i, fd in enumerate(frame_descriptions)
        if fd.get("event_type")
    ]
    selected = set(event_indices[:k])

    remaining = k - len(selected)
    if remaining > 0:
        non_event = [i for i in range(len(frame_descriptions)) if i not in selected]
        if non_event:
            # Pick `remaining` indices spaced as evenly as possible.
            step = len(non_event) / remaining
            for j in range(remaining):
                pick = int(j * step)
                if pick < len(non_event):
                    selected.add(non_event[pick])

    return [frame_descriptions[i] for i in sorted(selected)]
