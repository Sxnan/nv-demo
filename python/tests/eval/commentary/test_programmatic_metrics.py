from eval.commentary.programmatic_metrics import (
    compute_silence_rate, compute_replay_past_tense_rate,
    SILENCE_CHAR_THRESHOLD, NON_LIVE_DOMINANT_RATIO,
)


def test_silence_rate_happy_path():
    items = [
        {"category": "empty",   "commentary": "中场倒脚"},          # 4 chars  silent
        {"category": "empty",   "commentary": ""},                 # 0       silent
        {"category": "empty",   "commentary": "比赛继续，皇马0-1落后。回放显示罗本挥手致意"},  # 23 chars, >12 chars
        {"category": "event",   "commentary": "白衣7号破门"},
        {"category": "replay",  "commentary": "回看刚才的动作"},
    ]
    m = compute_silence_rate(items)
    assert m.n_target == 3        # only empty segs are targets
    assert m.n_silent == 2        # the first two empty segs
    assert abs(m.silence_rate - 2 / 3) < 1e-9
    assert abs(m.avg_len_target - (4 + 0 + 23) / 3) < 1e-9


def test_silence_rate_no_empty_segs():
    items = [{"category": "event", "commentary": "x"}]
    m = compute_silence_rate(items)
    assert m.n_target == 0
    assert m.n_silent == 0
    assert m.silence_rate == 0.0
    assert m.avg_len_target == 0.0


def test_silence_rate_threshold_boundary():
    # commentary exactly == 12 chars → silent;  == 13 → not silent
    s12 = "一二三四五六七八九十一二"        # 12 chars
    s13 = "一二三四五六七八九十一二三"      # 13 chars
    assert len(s12) == 12
    assert len(s13) == 13
    items = [
        {"category": "empty", "commentary": s12},
        {"category": "empty", "commentary": s13},
    ]
    m = compute_silence_rate(items)
    assert m.n_silent == 1


def test_replay_past_tense_rate_happy_path():
    # 2 non-live-dominant segs (≥50% scene in {replay/celebration/stats_overlay})
    # 1 has past-tense marker, 1 doesn't
    items = [
        {"segment_id": "h1_00000000", "commentary": "回看刚才的破门动作"},
        {"segment_id": "h1_00010000", "commentary": "白衣7号禁区劲射破门"},
        {"segment_id": "h1_00020000", "commentary": "中场倒脚"},   # live, not target
    ]
    frame_data = {
        "h1_00000000": {"result": [
            {"scene_type": "replay"}, {"scene_type": "replay"},
            {"scene_type": "live"},
        ]},   # 2/3 = 67% non-live → target
        "h1_00010000": {"result": [
            {"scene_type": "celebration"}, {"scene_type": "celebration"},
            {"scene_type": "live"}, {"scene_type": "live"},
        ]},   # 2/4 = 50% non-live → target (boundary inclusive)
        "h1_00020000": {"result": [
            {"scene_type": "live"}, {"scene_type": "live"},
        ]},   # 0% → not target
    }
    m = compute_replay_past_tense_rate(items, frame_data)
    assert m.n_target == 2
    assert m.n_past == 1
    assert abs(m.past_tense_rate - 0.5) < 1e-9


def test_replay_past_tense_rate_no_targets():
    items = [{"segment_id": "h1_00000000", "commentary": "x"}]
    frame_data = {"h1_00000000": {"result": [{"scene_type": "live"}]}}
    m = compute_replay_past_tense_rate(items, frame_data)
    assert m.n_target == 0
    assert m.n_past == 0
    assert m.past_tense_rate == 0.0


def test_replay_past_tense_rate_missing_frame_data():
    items = [{"segment_id": "unknown_id", "commentary": "x"}]
    frame_data = {}
    m = compute_replay_past_tense_rate(items, frame_data)
    # segments without frame data are skipped (not counted in target)
    assert m.n_target == 0


def test_replay_past_tense_markers():
    """Verify the past-tense regex catches a variety of markers."""
    frame_data = {"s": {"result": [{"scene_type": "replay"}] * 5}}
    for marker, expected_past in [
        ("回看那一记射门", True),
        ("慢动作回放显示...", True),
        ("刚刚的破门", True),
        ("白衣球员射门破门", False),       # no past marker
        ("等会儿我们看回放", True),         # "回放" alone is enough
        ("那个进球真精彩", True),
        ("前一刻还在中场", True),
    ]:
        m = compute_replay_past_tense_rate(
            [{"segment_id": "s", "commentary": marker}], frame_data)
        assert m.n_target == 1
        assert m.n_past == (1 if expected_past else 0), f"failed on: {marker}"


def test_constants_exposed():
    """Make sure thresholds are module-level constants (so callers can read them)."""
    assert SILENCE_CHAR_THRESHOLD == 12
    assert NON_LIVE_DOMINANT_RATIO == 0.5
