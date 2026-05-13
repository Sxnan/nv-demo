from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


SILENCE_CHAR_THRESHOLD = 12
NON_LIVE_DOMINANT_RATIO = 0.5
NON_LIVE_SCENES = ("replay", "celebration", "stats_overlay")

_PAST_TENSE_RE = re.compile(
    r"刚才|回看|回放|慢动作|刚刚|那一记|那个进球|那次|前一刻|那个"
)


@dataclass
class SilenceMetrics:
    silence_rate: float
    n_target: int
    n_silent: int
    avg_len_target: float


@dataclass
class ReplayPastTenseMetrics:
    past_tense_rate: float
    n_target: int
    n_past: int


def compute_silence_rate(per_seg_items: list[dict[str, Any]]) -> SilenceMetrics:
    target = [it for it in per_seg_items if it.get("category") == "empty"]
    if not target:
        return SilenceMetrics(silence_rate=0.0, n_target=0,
                              n_silent=0, avg_len_target=0.0)
    silent = [it for it in target
              if len(it.get("commentary", "")) <= SILENCE_CHAR_THRESHOLD]
    avg_len = sum(len(it.get("commentary", "")) for it in target) / len(target)
    return SilenceMetrics(
        silence_rate=len(silent) / len(target),
        n_target=len(target),
        n_silent=len(silent),
        avg_len_target=avg_len,
    )


def compute_replay_past_tense_rate(
    per_seg_items: list[dict[str, Any]],
    frame_data: dict[str, dict[str, Any]],
) -> ReplayPastTenseMetrics:
    target_items: list[dict[str, Any]] = []
    for it in per_seg_items:
        sid = it.get("segment_id")
        fd = frame_data.get(sid)
        if not fd:
            continue
        frames = fd.get("result") or []
        if not frames:
            continue
        non_live = sum(1 for f in frames if f.get("scene_type") in NON_LIVE_SCENES)
        if non_live / len(frames) >= NON_LIVE_DOMINANT_RATIO:
            target_items.append(it)

    if not target_items:
        return ReplayPastTenseMetrics(past_tense_rate=0.0, n_target=0, n_past=0)

    past = [it for it in target_items
            if _PAST_TENSE_RE.search(it.get("commentary", ""))]
    return ReplayPastTenseMetrics(
        past_tense_rate=len(past) / len(target_items),
        n_target=len(target_items),
        n_past=len(past),
    )
