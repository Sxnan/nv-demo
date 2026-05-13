from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from eval.data_loader import LabeledEvent

SEGMENT_DURATION_MS = 10_000
HALF_DURATION_MS_DEFAULT = 2_700_000


@dataclass(frozen=True)
class EvalSegment:
    half: int
    start_ms: int
    end_ms: int
    video_path: Path
    category: str

    @property
    def segment_id(self) -> str:
        return f"h{self.half}_{self.start_ms:08d}"


@dataclass
class ScoreTimeline:
    points: list[tuple[int, int, str]]  # (half, position_ms, "H-A")

    def score_at(self, *, half: int, position_ms: int) -> str:
        current = "0-0"
        for h, pos, score in self.points:
            if (h, pos) <= (half, position_ms):
                current = score
            else:
                break
        return current


def build_segments(
    half_duration_ms: int = HALF_DURATION_MS_DEFAULT,
    video_dir: Path | None = None,
) -> list[EvalSegment]:
    out: list[EvalSegment] = []
    for half in (1, 2):
        vp = (video_dir / f"{half}_720p.mp4") if video_dir else Path(f"/fake/{half}_720p.mp4")
        n = half_duration_ms // SEGMENT_DURATION_MS
        for i in range(n):
            out.append(EvalSegment(
                half=half,
                start_ms=i * SEGMENT_DURATION_MS,
                end_ms=(i + 1) * SEGMENT_DURATION_MS,
                video_path=vp,
                category="unsampled",
            ))
    return out


def _segment_for(half: int, position_ms: int, segs: list[EvalSegment]) -> EvalSegment | None:
    for s in segs:
        if s.half == half and s.start_ms <= position_ms < s.end_ms:
            return s
    return None


def sample_subset(
    segs: list[EvalSegment],
    *,
    v2_events: list[LabeledEvent],
    replay_events: list[LabeledEvent],
    n_empty: int,
    n_replay: int,
    n_event: int | None = None,
    seed: int = 42,
) -> list[EvalSegment]:
    """Sample a subset of segments by category.

    n_event=None → include ALL event segments (default for event-recall focus).
    n_event=int  → sample at most n_event event segments (for prod-realistic
                    distribution where event windows are a minority).
    """
    rng = random.Random(seed)

    event_seg_keys = set()
    for ev in v2_events:
        s = _segment_for(ev.half, ev.position_ms, segs)
        if s:
            event_seg_keys.add((s.half, s.start_ms))

    replay_seg_keys = set()
    for ev in replay_events:
        s = _segment_for(ev.half, ev.position_ms, segs)
        if s:
            replay_seg_keys.add((s.half, s.start_ms))

    empty_pool = [s for s in segs
                  if (s.half, s.start_ms) not in event_seg_keys
                  and (s.half, s.start_ms) not in replay_seg_keys]
    rng.shuffle(empty_pool)

    replay_only = [s for s in segs if (s.half, s.start_ms) in replay_seg_keys
                   and (s.half, s.start_ms) not in event_seg_keys]
    rng.shuffle(replay_only)

    event_pool = [s for s in segs if (s.half, s.start_ms) in event_seg_keys]
    if n_event is not None:
        rng.shuffle(event_pool)
        event_pool = event_pool[:n_event]

    sampled: list[EvalSegment] = []
    for s in event_pool:
        sampled.append(EvalSegment(s.half, s.start_ms, s.end_ms, s.video_path, "event"))
    for s in replay_only[:n_replay]:
        sampled.append(EvalSegment(s.half, s.start_ms, s.end_ms, s.video_path, "replay"))
    for s in empty_pool[:n_empty]:
        sampled.append(EvalSegment(s.half, s.start_ms, s.end_ms, s.video_path, "empty"))
    return sampled


def build_score_timeline(goal_events: list[LabeledEvent]) -> ScoreTimeline:
    goals = [g for g in goal_events if g.mapped_event_type == "goal"]
    goals = sorted(goals, key=lambda g: (g.half, g.position_ms))
    home, away = 0, 0
    points: list[tuple[int, int, str]] = []
    for g in goals:
        if g.team == "home":
            home += 1
        elif g.team == "away":
            away += 1
        points.append((g.half, g.position_ms, f"{home}-{away}"))
    return ScoreTimeline(points=points)
