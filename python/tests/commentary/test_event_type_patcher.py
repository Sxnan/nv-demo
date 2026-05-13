"""Tests for event_type_patcher: deterministic description→event_type fix."""
from __future__ import annotations

from nv_demo.commentary.event_type_patcher import (
    patch_event_types, patch_frame_descriptions,
)


def _frame(desc: str, event_type=None, scene_type="live"):
    return {
        "frame_seq": 0, "offset_ms": 0,
        "description": desc,
        "event_type": event_type,
        "scene_type": scene_type,
        "score": None, "match_time": None, "event_confidence": None,
    }


# ── Goal patches ─────────────────────────────────────────────────────────────

def test_adds_goal_when_description_has_ball_in_net():
    f = _frame("白衣球员完成射门动作，足球越过球门线进入网窝。", event_type=["attack"])
    out = patch_event_types(f)
    assert sorted(out["event_type"]) == ["attack", "goal"]


def test_adds_goal_for_celebration_phrase():
    f = _frame("白衣7号张开双臂跑向角旗区庆祝。", event_type=None, scene_type="celebration")
    out = patch_event_types(f)
    assert "goal" in out["event_type"]


def test_skips_negated_goal_keyword():
    """球尚未进入球网 should NOT trigger goal."""
    f = _frame("足球飞向球门，但球尚未进入球网。", event_type=["attack"])
    out = patch_event_types(f)
    assert out["event_type"] == ["attack"]  # unchanged


def test_skips_invalid_goal():
    f = _frame("画面看起来像入网，但裁判判定为越位，进球无效。", event_type=None)
    out = patch_event_types(f)
    assert not out.get("event_type")


def test_does_not_double_add():
    f = _frame("足球进入网窝，白衣球员奔跑庆祝。", event_type=["goal"])
    out = patch_event_types(f)
    assert out["event_type"].count("goal") == 1


# ── Scene type guards ────────────────────────────────────────────────────────

def test_skips_replay_scene():
    """replay frames should NOT get event_type tags even if description matches."""
    f = _frame("足球进入网窝，慢动作回放。", event_type=None, scene_type="replay")
    out = patch_event_types(f)
    assert not out.get("event_type")


def test_skips_stats_overlay_scene():
    f = _frame("画面被欧冠 Logo 覆盖。", event_type=None, scene_type="stats_overlay")
    out = patch_event_types(f)
    assert not out.get("event_type")


# ── Other event classes ──────────────────────────────────────────────────────

def test_adds_dead_ball_for_corner_setup():
    f = _frame("足球停在角球弧，红衣23号准备主罚角球。", event_type=None)
    out = patch_event_types(f)
    assert "dead_ball" in out["event_type"]


def test_adds_kickoff_for_center_circle_restart():
    f = _frame("中圈附近的球场全景，双方球员准备开球。", event_type=None)
    out = patch_event_types(f)
    assert "kickoff" in out["event_type"]


def test_adds_foul_for_card():
    f = _frame("裁判出示黄牌，红衣7号低头懊恼。", event_type=None)
    out = patch_event_types(f)
    assert "foul" in out["event_type"]


def test_adds_attack_for_shot():
    f = _frame("白衣10号禁区内劲射，门将扑出。", event_type=None)
    out = patch_event_types(f)
    assert "attack" in out["event_type"]


# ── No-op cases ──────────────────────────────────────────────────────────────

def test_no_op_when_description_is_neutral():
    f = _frame("白衣球员在中场倒脚，红衣球员防守站位。", event_type=None)
    out = patch_event_types(f)
    assert not out.get("event_type")


def test_no_op_returns_same_object_when_unchanged():
    """Optimization: if no patch needed, return the input dict unchanged."""
    f = _frame("白衣球员中场倒脚。", event_type=["attack"])
    out = patch_event_types(f)
    assert out is f


def test_returns_new_dict_when_patched():
    """When patched, should not mutate the input."""
    f = _frame("足球进入网窝。", event_type=None)
    out = patch_event_types(f)
    assert out is not f
    assert f.get("event_type") is None  # input unchanged


# ── Batch helper ─────────────────────────────────────────────────────────────

def test_patch_frame_descriptions_batches():
    frames = [
        _frame("白衣球员中场倒脚。"),                                              # no-op
        _frame("足球进入网窝。", event_type=None),                                # +goal
        _frame("足球停在角球弧附近，准备主罚角球。", event_type=None),               # +dead_ball
    ]
    out = patch_frame_descriptions(frames)
    assert len(out) == 3
    assert not out[0].get("event_type")
    assert "goal" in out[1]["event_type"]
    assert "dead_ball" in out[2]["event_type"]


# ── Segment-level cross-frame smoothing ──────────────────────────────────────

from nv_demo.commentary.event_type_patcher import patch_segment_event_types


def _seg_frame(seq, desc, event_type=None, scene_type="live"):
    return {
        "frame_seq": seq, "offset_ms": seq * 500,
        "description": desc,
        "event_type": event_type,
        "scene_type": scene_type,
        "score": None, "match_time": None, "event_confidence": None,
    }


def test_segment_smoothing_goal_off_by_default():
    """Goal smoothing is opt-in; default should NOT propagate goal."""
    frames = [
        _seg_frame(0, "白衣球员射门。", event_type=["attack"]),
        _seg_frame(1, "足球越过球门线进入网窝。", event_type=["goal", "attack"]),
        _seg_frame(2, "白衣球员转身奔跑。", scene_type="celebration"),
        _seg_frame(3, "队友赶来拥抱。", scene_type="celebration"),
    ]
    out = patch_segment_event_types(frames)  # default: enable_goal_smoothing=False
    assert "goal" not in (out[2].get("event_type") or [])
    assert "goal" not in (out[3].get("event_type") or [])


def test_segment_smoothing_propagates_goal_when_enabled():
    """With enable_goal_smoothing=True, goal propagates across celebration."""
    frames = [
        _seg_frame(0, "比赛进行中，白衣球员控球。"),
        _seg_frame(1, "白衣球员推进。"),
        _seg_frame(2, "白衣球员禁区内起脚射门。", event_type=["attack"]),
        _seg_frame(3, "球飞向球门。"),
        _seg_frame(4, "足球越过球门线进入网窝。", event_type=["goal", "attack"]),
        _seg_frame(5, "白衣球员转身奔跑。", scene_type="celebration"),
        _seg_frame(6, "队友赶来拥抱。", scene_type="celebration"),
        _seg_frame(7, "镜头切到看台。", scene_type="celebration"),
        _seg_frame(8, "球员击掌后回到中场。", scene_type="celebration"),
    ]
    out = patch_segment_event_types(frames, enable_goal_smoothing=True)
    for k in range(5, 9):
        assert "goal" in (out[k]["event_type"] or []), \
            f"frame {k} should have goal after smoothing, got {out[k].get('event_type')}"


def test_segment_smoothing_does_not_propagate_to_celebration_without_goal_anchor():
    """Celebration cluster with NO goal frame nearby → no propagation even when enabled."""
    frames = [
        _seg_frame(0, "比赛进行中。"),
        _seg_frame(1, "白衣球员转身。", scene_type="celebration"),
        _seg_frame(2, "队友交流。", scene_type="celebration"),
        _seg_frame(3, "回到中场。"),
    ]
    out = patch_segment_event_types(frames, enable_goal_smoothing=True)
    assert not (out[1].get("event_type") or [])
    assert not (out[2].get("event_type") or [])


def test_segment_smoothing_dead_ball_gap_fill():
    frames = [
        _seg_frame(0, "球员散开站立等待。", event_type=["dead_ball"]),
        _seg_frame(1, "镜头切到主罚球员特写。"),
        _seg_frame(2, "裁判鸣哨示意可以开球。", event_type=["dead_ball"]),
    ]
    out = patch_segment_event_types(frames)
    assert "dead_ball" in (out[1]["event_type"] or [])


def test_segment_smoothing_no_dead_ball_fill_at_edges():
    """Don't fill dead_ball when only one neighbor has it."""
    frames = [
        _seg_frame(0, "球员散开。", event_type=["dead_ball"]),
        _seg_frame(1, "比赛恢复，白衣球员推进。"),
        _seg_frame(2, "继续推进。"),
    ]
    out = patch_segment_event_types(frames)
    assert not (out[1].get("event_type") or [])
    assert not (out[2].get("event_type") or [])


def test_segment_smoothing_foul_backward_propagation():
    frames = [
        _seg_frame(0, "白衣球员铲球后倒地不起，对方球员越过其继续推进。"),
        _seg_frame(1, "裁判鸣哨指着犯规者，比赛中断。", event_type=["foul"]),
    ]
    out = patch_segment_event_types(frames)
    assert "foul" in (out[0]["event_type"] or [])


def test_segment_smoothing_foul_no_backprop_without_injury_keyword():
    """If previous frame description doesn't mention injury, don't backprop."""
    frames = [
        _seg_frame(0, "白衣球员推进，红衣球员上前防守。"),
        _seg_frame(1, "裁判鸣哨，比赛中断。", event_type=["foul"]),
    ]
    out = patch_segment_event_types(frames)
    assert not (out[0].get("event_type") or [])


def test_segment_smoothing_preserves_identity_for_unchanged_frames():
    """Optimization: unchanged frames returned as-is (same object)."""
    frames = [
        _seg_frame(0, "比赛进行中。"),
        _seg_frame(1, "白衣球员推进。"),
    ]
    out = patch_segment_event_types(frames)
    assert out[0] is frames[0]
    assert out[1] is frames[1]


def test_segment_smoothing_handles_empty_and_single_frame():
    assert patch_segment_event_types([]) == []
    one = [_seg_frame(0, "比赛进行中。")]
    out = patch_segment_event_types(one)
    assert out == one  # unchanged


def test_segment_smoothing_celebration_anchor_from_adjacent_live_goal_when_enabled():
    """Goal tagged on a live frame immediately followed by celebration run."""
    frames = [
        _seg_frame(0, "白衣球员射门。", event_type=["attack"]),
        _seg_frame(1, "球进入网窝。", event_type=["goal", "attack"]),
        _seg_frame(2, "白衣球员奔跑。", scene_type="celebration"),
        _seg_frame(3, "队友拥抱。", scene_type="celebration"),
    ]
    out = patch_segment_event_types(frames, enable_goal_smoothing=True)
    assert "goal" in (out[2]["event_type"] or [])
    assert "goal" in (out[3]["event_type"] or [])
