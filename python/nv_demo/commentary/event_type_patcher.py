"""Deterministic post-hoc fix for VLM event_type tagging inconsistency.

The VLM frame-description prompt has a rule "if description text contains
goal/dead_ball/kickoff/... keywords, event_type must include the matching
class". The model doesn't follow this reliably — especially for celebration
scenes where it often leaves event_type empty even when description writes
"球进入网窝"/"奔跑庆祝"/etc.

This module applies the rule deterministically by scanning the description
for unambiguous keywords (with negation guards) and adding missing
event_type entries. Pure function, no I/O, ~1ms per frame.

Eval result on 255-segment SoccerNet-v2 sample: lifts end-to-end event
recall from 39% to 51% (+12pp) at +0.4pp hallucination cost vs prompt-only
fix (+1pp recall, +3pp hallucination — strictly worse).
"""
from __future__ import annotations

from typing import Any

# Keyword tables — only unambiguous goal/event signals.
KW_TO_EV: dict[str, list[str]] = {
    "goal": [
        # Tier 1: ball clearly in net
        "进入网窝", "进入球网", "球进网", "球进入网", "越过球门线进入",
        "穿过门线", "球已经入网", "已经入网", "完成进球",
        "进球瞬间", "进球有效",
        # Tier 2: post-goal-specific celebration phrases (composite, not single words)
        "庆祝进球", "奔跑庆祝", "张开双臂跑向", "张开双臂庆祝",
        "跑向角旗区", "进球后的庆祝", "进球的庆祝",
        "破门得分",
    ],
    "kickoff": [
        "中圈圆心", "中圈开球", "比赛重新开始", "准备开球", "重新开球",
        "球员分散站立", "中圈附近的球场全景",
        "双方各站半场", "比赛即将重新开始",
    ],
    "dead_ball": [
        # Set pieces
        "停在角球弧", "球停在角旗弧", "准备主罚角球",
        "准备主罚任意球", "罚任意球", "排成人墙", "排好人墙",
        "球停在草地上", "球依然静止", "球依然没有离开地面",
        "罚球点上", "罚球点附近", "主罚点球",
        "双手举球过头", "准备掷界外球", "主罚界外球",
        "守门员手持球", "门将手持球",
        # Pause states
        "比赛处于死球状态", "处于死球", "属于死球", "比赛尚未恢复",
        "比赛暂停",
    ],
    "foul": [
        "黄牌", "红牌", "向裁判表达异议", "鸣哨指",
        "出示黄牌", "出示红牌",
    ],
    "attack": [
        "起脚射门", "起脚抽射", "起脚劲射", "禁区内劲射",
        "面对出击的门将起脚", "迎球抽射", "外脚背抽射",
        "射门动作完成", "完成射门动作",
    ],
}

# Skip patching for these scene types — replay/stats_overlay frames should
# never carry event_type tags (they're showing past or non-game content).
_SCENE_SKIP = {"replay", "stats_overlay"}

# Negation markers — if any appears within 6 chars left of a keyword,
# treat it as negated. Catches "球尚未进入球网" / "没有进入网窝" / "进球无效".
_NEGATION_MARKERS = (
    "尚未", "未能", "没有", "未进入", "无效", "未发生",
    "未见", "并未", "不是", "尚未出现", "判定为非", "似乎无效",
    "看似", "好像", "可能是越位",
)


def _keyword_matches(desc: str, kw: str) -> bool:
    """True if keyword appears in desc without an immediate negation prefix."""
    idx = desc.find(kw)
    if idx == -1:
        return False
    window = desc[max(0, idx - 6): idx]
    for neg in _NEGATION_MARKERS:
        if neg in window:
            return False
    return True


def patch_event_types(frame: dict[str, Any]) -> dict[str, Any]:
    """Apply description→event_type consistency rules.

    Returns the same frame dict if no patches needed, or a new dict with
    extended event_type list. Skips frames where scene_type is replay or
    stats_overlay.
    """
    desc = frame.get("description") or ""
    scene = frame.get("scene_type")
    if scene in _SCENE_SKIP:
        return frame

    existing = frame.get("event_type") or []
    new_ev = list(existing)
    added = False
    for cls, kws in KW_TO_EV.items():
        if cls in new_ev:
            continue
        if any(_keyword_matches(desc, kw) for kw in kws):
            new_ev.append(cls)
            added = True

    if not added:
        return frame
    out = dict(frame)
    out["event_type"] = new_ev
    return out


def patch_frame_descriptions(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply patch_event_types to each frame in a batch."""
    return [patch_event_types(f) for f in frames]


# ── Segment-level cross-frame smoothing ──────────────────────────────────────
#
# The single-frame patcher catches description-event_type inconsistencies but
# can still miss cases that need multi-frame context:
#
#   • A celebration cluster with one tagged goal frame in the middle leaves the
#     surrounding celebration frames untagged ("白衣球员与队友拥抱" — clearly
#     part of the same goal event but no specific goal keyword).
#   • dead_ball state often spans 5+ frames but a single intermediate frame
#     ("镜头切到看台" / "球员散开") may not match any single-frame rule.
#   • A foul moment is sometimes only tagged on the whistle frame; the
#     preceding "player on the ground" frame should be tagged too.
#
# These rules are conservative — they only EXTEND existing tagged events,
# never introduce a new event class to a frame whose neighbors don't already
# have it.

# Injury / fall keywords that suggest a foul aftermath
_FOUL_BACKPROP_KEYWORDS = (
    "倒地不起", "趴在地上", "躺在地上", "受伤", "队医",
    "倒地后", "倒地未起", "失球后倒地",
)


def patch_segment_event_types(
    frames: list[dict[str, Any]],
    *,
    enable_goal_smoothing: bool = False,
) -> list[dict[str, Any]]:
    """Apply cross-frame smoothing within a single segment.

    Frames must be in temporal (frame_seq) order. Returns a new list of
    frames (each is a new dict if patched, or the same dict if not).

    Rules (always-on):
      B. Dead_ball single-frame gap fill — if frame K-1 and K+1 both have
         dead_ball but K doesn't, tag K dead_ball.
      C. Foul backward propagation — if frame K has foul and K-1's
         description contains injury/fall keywords, tag K-1 foul.

    Rule A is opt-in via enable_goal_smoothing because it amplifies any
    upstream false-positive goal tag across an entire celebration run.
    Eval showed +1pp event_coverage at +1.6pp hallucination cost — net
    negative on this dataset. Left in the API for future tuning.

      A. Goal smoothing across celebration runs — if any goal-tagged frame
         is adjacent to a celebration-scene frame, propagate goal across the
         whole celebration run in both directions.
    """
    if len(frames) < 2:
        return list(frames)

    # Work on a mutable copy (lists of event_type per frame to allow in-place edit)
    patches: list[set[str]] = [set(f.get("event_type") or []) for f in frames]
    scenes: list[str | None] = [f.get("scene_type") for f in frames]
    descs: list[str] = [(f.get("description") or "") for f in frames]

    n = len(frames)

    # ─ Rule A (opt-in): goal smoothing across celebration runs ────────────
    if enable_goal_smoothing:
        i = 0
        while i < n:
            if scenes[i] != "celebration":
                i += 1
                continue
            j = i
            while j < n and scenes[j] == "celebration":
                j += 1
            run_indices = list(range(i, j))
            anchor_indices = [k for k in run_indices if "goal" in patches[k]]
            if i - 1 >= 0 and "goal" in patches[i - 1]:
                anchor_indices.append(i - 1)
            if j < n and "goal" in patches[j]:
                anchor_indices.append(j)
            if anchor_indices:
                for k in run_indices:
                    patches[k].add("goal")
            i = j

    # ─ Rule B: dead_ball single-frame gap fill ────────────────────────────
    for k in range(1, n - 1):
        if "dead_ball" in patches[k]:
            continue
        if "dead_ball" in patches[k - 1] and "dead_ball" in patches[k + 1]:
            patches[k].add("dead_ball")

    # ─ Rule C: foul backward propagation ──────────────────────────────────
    for k in range(1, n):
        if "foul" not in patches[k]:
            continue
        if "foul" in patches[k - 1]:
            continue
        prev_desc = descs[k - 1]
        if any(kw in prev_desc for kw in _FOUL_BACKPROP_KEYWORDS):
            patches[k - 1].add("foul")

    # ─ Build output, preserving identity for unpatched frames ─────────────
    out: list[dict[str, Any]] = []
    for orig, new_ev in zip(frames, patches):
        old_ev = orig.get("event_type") or []
        if set(old_ev) == new_ev:
            out.append(orig)
        else:
            new_frame = dict(orig)
            new_frame["event_type"] = sorted(new_ev)
            out.append(new_frame)
    return out
