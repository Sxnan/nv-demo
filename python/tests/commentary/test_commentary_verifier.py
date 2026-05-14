"""Tests for commentary_verifier: LLM-as-judge production gate."""
from __future__ import annotations

import json
from unittest.mock import MagicMock

from nv_demo.commentary.commentary_verifier import verify_commentary


def _mock_client(verifier_response: str):
    client = MagicMock()
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content=verifier_response))]
    client.chat.completions.create.return_value = resp
    return client


def _frames(*event_types):
    return [
        {"frame_seq": i, "description": f"frame {i} desc", "event_type": list(et) if et else None,
         "scene_type": "live", "score": None}
        for i, et in enumerate(event_types)
    ]


# ── Grounded commentary passes ──────────────────────────────────────────────

def test_grounded_commentary_passes():
    client = _mock_client('{"factually_grounded": true, "fabrications": []}')
    should_emit, fabs = verify_commentary(
        client=client, model="judge", commentary="白衣7号禁区内劲射，门将扑出。",
        frame_descriptions=_frames(["attack"]),
    )
    assert should_emit is True
    assert fabs == []


def test_fabricated_commentary_blocked():
    client = _mock_client('{"factually_grounded": false, "fabrications": ["进球"]}')
    should_emit, fabs = verify_commentary(
        client=client, model="judge", commentary="白衣7号破门！比分变为1比0。",
        frame_descriptions=_frames(["attack"]),
    )
    assert should_emit is False
    assert "进球" in fabs


# ── Short-circuit cases skip verifier ──────────────────────────────────────

def test_empty_commentary_passes_through():
    """Don't waste a verifier call on already-empty commentary."""
    client = _mock_client('this should never be called')
    should_emit, fabs = verify_commentary(
        client=client, model="judge", commentary="",
        frame_descriptions=_frames(),
    )
    assert should_emit is True
    assert fabs == []
    client.chat.completions.create.assert_not_called()


def test_short_commentary_passes_through():
    """≤12 chars already in the 'short-circuit' band, no need to verify."""
    client = _mock_client('this should never be called')
    should_emit, _ = verify_commentary(
        client=client, model="judge", commentary="双方角力。",
        frame_descriptions=_frames(),
    )
    assert should_emit is True
    client.chat.completions.create.assert_not_called()


# ── Fail-open behavior ─────────────────────────────────────────────────────

def test_parse_error_fails_open():
    client = _mock_client("not json at all")
    should_emit, fabs = verify_commentary(
        client=client, model="judge", commentary="白衣7号劲射破门！",
        frame_descriptions=_frames(["attack"]),
    )
    assert should_emit is True
    assert fabs == []


def test_api_error_fails_open():
    client = MagicMock()
    client.chat.completions.create.side_effect = RuntimeError("API timeout")
    should_emit, fabs = verify_commentary(
        client=client, model="judge", commentary="白衣7号劲射破门！",
        frame_descriptions=_frames(["attack"]),
    )
    assert should_emit is True
    assert fabs == []


def test_missing_factually_grounded_field_fails_open():
    client = _mock_client('{"fabrications": ["something"]}')  # missing key
    should_emit, fabs = verify_commentary(
        client=client, model="judge", commentary="白衣7号劲射破门！",
        frame_descriptions=_frames(["attack"]),
    )
    # Defaults to True (grounded) when field missing
    assert should_emit is True


# ── Markdown fence handling ────────────────────────────────────────────────

def test_handles_markdown_code_fence():
    fenced = '```json\n{"factually_grounded": false, "fabrications": ["fake"]}\n```'
    client = _mock_client(fenced)
    should_emit, fabs = verify_commentary(
        client=client, model="judge", commentary="some made up content here",
        frame_descriptions=_frames(["attack"]),
    )
    assert should_emit is False
    assert fabs == ["fake"]


# ── Fabrications field robustness ──────────────────────────────────────────

def test_fabrications_field_can_be_missing():
    client = _mock_client('{"factually_grounded": false}')
    should_emit, fabs = verify_commentary(
        client=client, model="judge", commentary="some content here longer than 12",
        frame_descriptions=_frames(["attack"]),
    )
    assert should_emit is False
    assert fabs == []


def test_fabrications_non_list_is_normalized_to_empty():
    client = _mock_client('{"factually_grounded": false, "fabrications": "not a list"}')
    should_emit, fabs = verify_commentary(
        client=client, model="judge", commentary="some content here longer than 12",
        frame_descriptions=_frames(["attack"]),
    )
    assert should_emit is False
    assert fabs == []


# ── Deterministic evidence override ─────────────────────────────────────────

from nv_demo.commentary.commentary_verifier import (
    has_goal_evidence, score_appears_in_segment,
    apply_evidence_override, should_emit_commentary,
)


def _frame(desc="", event_type=None, scene_type="live", score=None):
    return {"frame_seq": 0, "description": desc,
            "event_type": event_type, "scene_type": scene_type, "score": score}


def test_has_goal_evidence_event_type():
    frames = [_frame(event_type=["attack"]), _frame(event_type=["goal"])]
    assert has_goal_evidence(frames) is True


def test_has_goal_evidence_celebration_run():
    frames = [_frame(scene_type="live"),
              _frame(scene_type="celebration"),
              _frame(scene_type="celebration"),
              _frame(scene_type="celebration")]
    assert has_goal_evidence(frames) is True


def test_has_goal_evidence_score_change():
    frames = [_frame(score="RM 0-0 BAY"), _frame(score="RM 0-1 BAY")]
    assert has_goal_evidence(frames) is True


def test_has_goal_evidence_description_keyword():
    frames = [_frame(desc="球已经越过球门线进入网窝")]
    assert has_goal_evidence(frames) is True


def test_has_goal_evidence_negative():
    """Pure attack segment with no goal signal — no evidence."""
    frames = [_frame(desc="白衣球员中场倒脚", event_type=["attack"])] * 5
    assert has_goal_evidence(frames) is False


def test_has_goal_evidence_single_celebration_insufficient():
    """One celebration frame is below the threshold (need ≥2)."""
    frames = [_frame(scene_type="celebration"), _frame(scene_type="live"), _frame(scene_type="live")]
    assert has_goal_evidence(frames) is False


def test_score_appears_in_segment():
    frames = [_frame(score="RM 0-0 BAY"), _frame(score="RM 0-1 BAY")]
    assert score_appears_in_segment("比分变为0比1", frames) is True
    assert score_appears_in_segment("比分变为2比2", frames) is False


def test_override_lets_real_goal_pass_when_event_type_goal():
    """Verifier flagged 破门 but event_type=goal → override allows."""
    frames = [_frame(event_type=["goal"]), _frame(event_type=["attack"])]
    overridden, remaining = apply_evidence_override(
        commentary="白衣7号反击劲射破门！皇马球员狂奔庆祝。",
        frame_descriptions=frames,
        fabrications=["白衣7号反击劲射破门"],
    )
    assert overridden is True
    assert remaining == []


def test_override_lets_real_goal_pass_when_celebration_cluster():
    """Verifier flagged 破门 but celebration cluster → override allows."""
    frames = [_frame(scene_type="celebration") for _ in range(3)]
    overridden, _ = apply_evidence_override(
        commentary="红衣9号补射破门！",
        frame_descriptions=frames,
        fabrications=["补射破门"],
    )
    assert overridden is True


def test_override_does_not_save_truly_fabricated_goal():
    """Verifier flagged 破门 + no evidence → keep suppressed."""
    frames = [_frame(desc="白衣球员中场倒脚", event_type=["attack"])]
    overridden, remaining = apply_evidence_override(
        commentary="白衣20号禁区外远射破门！比分扳平为2比2",
        frame_descriptions=frames,
        fabrications=["远射破门", "比分扳平为2比2"],
    )
    assert overridden is False
    assert "远射破门" in remaining
    assert "比分扳平为2比2" in remaining


def test_override_lets_real_score_number_pass():
    """If verifier flagged a score and that score is in segment, override."""
    frames = [_frame(score="RM 1-2 BAY"), _frame(score="RM 1-3 BAY")]
    overridden, _ = apply_evidence_override(
        commentary="比分变为1比3",
        frame_descriptions=frames,
        fabrications=["比分变为1比3"],
    )
    # 1-3 appears in segment + has goal evidence (score changed) → override
    assert overridden is True


def test_should_emit_commentary_uses_both_stages():
    """End-to-end: LLM verifier flags, override rescues."""
    client = _mock_client('{"factually_grounded": false, "fabrications": ["白衣7号破门"]}')
    frames = [_frame(event_type=["goal"])]
    should_emit, remaining = should_emit_commentary(
        client=client, model="judge",
        commentary="白衣7号禁区内劲射破门！",
        frame_descriptions=frames,
    )
    assert should_emit is True  # override rescued
    assert remaining == []


def test_should_emit_commentary_keeps_truly_fabricated_suppressed():
    client = _mock_client('{"factually_grounded": false, "fabrications": ["白衣7号头球破门"]}')
    frames = [_frame(desc="白衣球员中场倒脚")]  # no evidence
    should_emit, remaining = should_emit_commentary(
        client=client, model="judge",
        commentary="白衣7号禁区头球破门，比分变为1比0！",
        frame_descriptions=frames,
    )
    assert should_emit is False
    assert "白衣7号头球破门" in remaining


# ── V-up-3: ROLE-aware spoiler check ─────────────────────────────────────

from nv_demo.commentary.commentary_verifier import check_role_spoiler
from nv_demo.commentary.role_classifier import (
    ROLE_BUILDUP, ROLE_EVENT, ROLE_TRANSITION, ROLE_REPLAY, ROLE_QUIET,
)


def test_role_spoiler_buildup_with_goal_language_suppresses():
    """铺垫段 + 含 GOAL_LANGUAGE 词 → 抑制（剧透防护）"""
    allowed, reason = check_role_spoiler(ROLE_BUILDUP, "白衣7号即将打破僵局！")
    assert allowed is False
    assert "premature_goal" in reason or "spoiler" in reason


def test_role_spoiler_buildup_future_tense_suppresses():
    allowed, reason = check_role_spoiler(ROLE_BUILDUP, "马上要进球了！")
    assert allowed is False


def test_role_spoiler_buildup_clean_anticipation_allowed():
    """铺垫段 + 软铺垫语言 → 通过"""
    allowed, reason = check_role_spoiler(
        ROLE_BUILDUP, "白衣7号加速向禁区推进，节奏渐起……"
    )
    assert allowed is True
    assert reason is None


def test_role_spoiler_event_role_not_blocked_by_check():
    """事件段 + GOAL_LANGUAGE → V-up-3 不拦截（交给后续 LLM verifier）"""
    allowed, reason = check_role_spoiler(ROLE_EVENT, "白衣7号破门得分！")
    assert allowed is True


def test_role_spoiler_replay_role_not_blocked():
    """回顾段 + 过去时进球叙述 → V-up-3 不拦截"""
    allowed, reason = check_role_spoiler(
        ROLE_REPLAY, "刚才那记破门，慢动作回看显示越位在先。"
    )
    assert allowed is True


def test_role_spoiler_buildup_with_score_word_suppresses():
    """铺垫段 + 比分变化词 → 抑制"""
    allowed, reason = check_role_spoiler(
        ROLE_BUILDUP, "白衣7号准备扳平比分。"
    )
    assert allowed is False


def test_role_spoiler_quiet_role_with_goal_language_blocked():
    """平淡段也不该出现 goal language — 同样抑制"""
    allowed, reason = check_role_spoiler(ROLE_QUIET, "球员破门。")
    assert allowed is False
