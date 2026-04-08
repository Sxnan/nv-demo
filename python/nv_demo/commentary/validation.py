"""Post-processing validation for frame descriptions and commentary output."""
from __future__ import annotations

import re
from typing import Any


def _parse_score(score: str | None) -> tuple[int, int] | None:
    if not score or not isinstance(score, str):
        return None
    m = re.match(r"^(\d+)\s*-\s*(\d+)$", score.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _score_is_regression(prev: tuple[int, int], curr: tuple[int, int]) -> bool:
    return curr[0] < prev[0] or curr[1] < prev[1]


def validate_frame_descriptions(
    frame_descriptions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Apply validation rules to structured frame descriptions.

    Rules:
    1. Score monotonicity: scores can only increase. Regressions replaced with last valid score.
    2. Low confidence filter: event_confidence == "low" → event_type set to None.
    3. Non-live scene compliance: scene_type != "live" → event_type set to None.

    Returns a new list (does not mutate input).
    """
    if not frame_descriptions:
        return []

    result = []
    last_valid_score: tuple[int, int] | None = None

    for fd in frame_descriptions:
        fd = dict(fd)

        parsed = _parse_score(fd.get("score"))
        if parsed is not None:
            if last_valid_score is not None and _score_is_regression(last_valid_score, parsed):
                fd["score"] = f"{last_valid_score[0]}-{last_valid_score[1]}"
            else:
                last_valid_score = parsed

        if fd.get("event_confidence") == "low":
            fd["event_type"] = None

        if fd.get("scene_type") != "live":
            fd["event_type"] = None

        result.append(fd)

    return result


_FOURTH_WALL_PATTERNS = [
    r"从视频中可以看到",
    r"从画面中可以看到",
    r"根据画面显示",
    r"画面中显示",
    r"从画面上看",
    r"在画面中",
    r"视频显示",
    r"可以观察到",
]

_FOURTH_WALL_RE = re.compile(
    "(?:" + "|".join(_FOURTH_WALL_PATTERNS) + r")[，,]?"
)


def filter_fourth_wall(text: str) -> str:
    """Remove expressions that reveal AI identity (watching video/frames)."""
    result = _FOURTH_WALL_RE.sub("", text)
    result = re.sub(r"^[，,。.\s]+", "", result)
    return result.strip()
