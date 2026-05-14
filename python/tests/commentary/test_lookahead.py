"""Unit tests for LookaheadBuffer's pure step logic.

The KeyedProcessFunction wrapper around _lookahead_step is integration-tested
via mini Flink local cluster (separately).
"""
from __future__ import annotations

import pytest

from nv_demo.commentary.lookahead import _lookahead_step, IDLE_DROP_DEFAULT_MS


def _row(seg_id: str, fd_json: str = "[]"):
    """Build a simple namespace mimicking a PyFlink Row.

    Attribute name `frame_descriptions` matches the production Row column name
    so the pure function works identically for tests and real rows.
    """
    from types import SimpleNamespace
    return SimpleNamespace(
        segment_id=seg_id,
        segment_start_ts="2026-05-14T00:00:00",
        segment_end_ts="2026-05-14T00:00:06",
        frame_descriptions=fd_json,
    )


def test_first_segment_buffered_no_emit():
    """prev=None + current=R1 → buffer R1, no emit."""
    r1 = _row("S1", "[]")
    emit, new_prev, new_entered = _lookahead_step(
        prev=None, prev_entered_at=None, current=r1, now_ms=1000,
    )
    assert emit is None
    assert new_prev is r1
    assert new_entered == 1000


def test_second_segment_emits_pair():
    """prev=R1 + current=R2 → emit (R1, next_frame_descriptions=R2.frame_descriptions), buffer R2."""
    r1 = _row("S1", '[{"frame_seq": 1}]')
    r2 = _row("S2", '[{"frame_seq": 2}]')
    emit, new_prev, new_entered = _lookahead_step(
        prev=r1, prev_entered_at=500, current=r2, now_ms=2000,
    )
    assert emit is not None
    assert emit.segment_id == "S1"
    assert emit.frame_descriptions == '[{"frame_seq": 1}]'
    assert emit.next_frame_descriptions == '[{"frame_seq": 2}]'
    assert new_prev is r2
    assert new_entered == 2000


def test_idle_timer_should_fire_when_expired():
    from nv_demo.commentary.lookahead import _is_idle_expired
    assert _is_idle_expired(entered_at_ms=1000, now_ms=61500, idle_drop_ms=60000) is True


def test_idle_timer_should_not_fire_when_fresh():
    from nv_demo.commentary.lookahead import _is_idle_expired
    assert _is_idle_expired(entered_at_ms=1000, now_ms=30000, idle_drop_ms=60000) is False


def test_idle_timer_no_entered_at_returns_false():
    from nv_demo.commentary.lookahead import _is_idle_expired
    assert _is_idle_expired(entered_at_ms=None, now_ms=99999, idle_drop_ms=60000) is False


def test_default_idle_drop_ms():
    assert IDLE_DROP_DEFAULT_MS == 60000
