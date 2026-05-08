from nv_demo.commentary.frame_summary import select_top_event_frames


def _frame(idx, event_type=None, score=None):
    fd = {"frame_seq": idx, "offset_ms": idx * 500, "description": f"frame {idx}"}
    if event_type:
        fd["event_type"] = event_type
    if score:
        fd["score"] = score
    return fd


def test_returns_empty_for_empty_input():
    assert select_top_event_frames([], k=5) == []


def test_returns_all_when_under_limit():
    frames = [_frame(0), _frame(1), _frame(2)]
    assert select_top_event_frames(frames, k=5) == frames


def test_prefers_event_frames():
    frames = [
        _frame(0),
        _frame(1, event_type=["goal"]),
        _frame(2),
        _frame(3, event_type=["foul"]),
        _frame(4),
        _frame(5),
    ]
    out = select_top_event_frames(frames, k=3)
    assert len(out) == 3
    # Both event frames must be in output
    seqs = [f["frame_seq"] for f in out]
    assert 1 in seqs and 3 in seqs


def test_fills_with_evenly_spaced_when_few_events():
    frames = [_frame(i) for i in range(10)]
    frames[5]["event_type"] = ["goal"]
    out = select_top_event_frames(frames, k=4)
    assert len(out) == 4
    seqs = sorted(f["frame_seq"] for f in out)
    assert 5 in seqs  # event preserved
    # remaining 3 picks should span the range, not be clustered
    others = [s for s in seqs if s != 5]
    assert min(others) <= 2 and max(others) >= 7


def test_preserves_input_order_in_output():
    frames = [_frame(i, event_type=["x"]) for i in range(5)]
    out = select_top_event_frames(frames, k=3)
    seqs = [f["frame_seq"] for f in out]
    assert seqs == sorted(seqs)
