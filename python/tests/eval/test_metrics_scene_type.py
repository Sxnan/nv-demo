from eval.metrics.scene_type import score_scene_types


def test_score_scene_types_confusion_and_abstention():
    frames = [
        {"gt": "live",   "pred": "live"},
        {"gt": "live",   "pred": "replay"},
        {"gt": "replay", "pred": "replay"},
        {"gt": "live",   "pred": None},
        {"gt": None,     "pred": "live"},   # no gt — skipped
    ]
    m = score_scene_types(frames)
    assert m.accuracy == 2 / 3                # 4 valid, 2 correct ... wait
    # valid frames where gt and pred both non-null: 3
    # correct: live-live + replay-replay = 2
    # accuracy = 2/3
    assert m.abstention_rate == 1 / 4         # 1 of 4 (excluding gt=None)
    assert m.confusion[("live", "replay")] == 1
