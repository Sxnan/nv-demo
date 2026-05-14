"""Tests for ROLE classification based on (N, N+1) frame_descriptions."""
from __future__ import annotations

import pytest

from nv_demo.commentary.role_classifier import (
    ROLE_BUILDUP, ROLE_EVENT, ROLE_TRANSITION,
    ROLE_REPLAY, ROLE_QUIET,
    classify_recommended_role,
)


def _fd(seq, offset_ms, event_type=None, scene_type="live", description=""):
    return {
        "frame_seq": seq,
        "offset_ms": offset_ms,
        "event_type": event_type,
        "scene_type": scene_type,
        "description": description,
    }


def test_quiet_both_empty():
    current = [_fd(1, 0), _fd(2, 5000)]
    nxt = [_fd(3, 0), _fd(4, 5000)]
    assert classify_recommended_role(current, nxt) == ROLE_QUIET


def test_event_current_has_event():
    current = [_fd(1, 0), _fd(2, 5000, event_type=["attack"])]
    nxt = [_fd(3, 0)]
    assert classify_recommended_role(current, nxt) == ROLE_EVENT


def test_buildup_current_empty_next_has_event():
    current = [_fd(1, 0), _fd(2, 5000)]
    nxt = [_fd(3, 0, event_type=["goal"])]
    assert classify_recommended_role(current, nxt) == ROLE_BUILDUP


def test_replay_current_majority_replay():
    current = [
        _fd(1, 0, scene_type="replay"),
        _fd(2, 2000, scene_type="replay"),
        _fd(3, 4000, scene_type="celebration"),
        _fd(4, 6000, scene_type="live"),
    ]
    nxt = [_fd(5, 0)]
    assert classify_recommended_role(current, nxt) == ROLE_REPLAY


def test_transition_current_late_event_next_early_event():
    # Current segment has event in last 40% (offset >= 6000 of 10000ms)
    current = [
        _fd(1, 0),
        _fd(2, 4000),
        _fd(3, 7000, event_type=["attack"]),
        _fd(4, 9000, event_type=["attack"]),
    ]
    # Next segment has event in first 30%
    nxt = [
        _fd(5, 0, event_type=["goal"]),
        _fd(6, 5000),
    ]
    assert classify_recommended_role(current, nxt) == ROLE_TRANSITION


def test_buildup_takes_precedence_when_current_truly_quiet():
    # No events in current, event in next first half
    current = [_fd(1, 0), _fd(2, 5000)]
    nxt = [_fd(3, 1000, event_type=["foul"]), _fd(4, 8000)]
    assert classify_recommended_role(current, nxt) == ROLE_BUILDUP


def test_next_none_falls_back_to_event_or_quiet():
    """next_fds=None means lookahead operator hasn't filled — should not crash."""
    current = [_fd(1, 0, event_type=["attack"])]
    assert classify_recommended_role(current, None) == ROLE_EVENT
    current2 = [_fd(1, 0)]
    assert classify_recommended_role(current2, None) == ROLE_QUIET
