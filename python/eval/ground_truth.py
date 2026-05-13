from __future__ import annotations

from eval.data_loader import LabeledEvent
from eval.segment_builder import EvalSegment, ScoreTimeline

SCORE_AMBIGUITY_WINDOW_MS = 5_000


def events_in_segment(seg: EvalSegment, v2_events: list[LabeledEvent],
                      tolerance_ms: int = 1_000) -> set[str]:
    lo = seg.start_ms - tolerance_ms
    hi = seg.end_ms + tolerance_ms
    out: set[str] = set()
    for ev in v2_events:
        if ev.half != seg.half:
            continue
        if lo <= ev.position_ms <= hi and ev.mapped_event_type:
            out.add(ev.mapped_event_type)
    return out


def active_camera_at(half: int, position_ms: int,
                     camera_events: list[LabeledEvent]) -> str | None:
    best: LabeledEvent | None = None
    for ev in camera_events:
        if ev.half != half or ev.position_ms > position_ms:
            continue
        if best is None or ev.position_ms > best.position_ms:
            best = ev
    return best.mapped_scene_type if best else None


def expected_clock(half: int, position_ms: int, *,
                   convention: str = "continuous") -> str:
    if convention == "continuous":
        total_sec = (half - 1) * 45 * 60 + position_ms // 1000
    elif convention == "half-resetting":
        total_sec = position_ms // 1000
    else:
        raise ValueError(f"unknown convention: {convention}")
    return f"{total_sec // 60:02d}:{total_sec % 60:02d}"


def expected_score(*, half: int, position_ms: int, timeline: ScoreTimeline) -> str:
    return timeline.score_at(half=half, position_ms=position_ms)


def is_score_ambiguous(*, half: int, position_ms: int, timeline: ScoreTimeline) -> bool:
    for h, pos, _ in timeline.points:
        if h == half and abs(pos - position_ms) <= SCORE_AMBIGUITY_WINDOW_MS:
            return True
    return False
