from eval.metrics.match_time import score_match_times


def test_score_match_times_within_10s_tolerance():
    samples = [
        {"expected": "07:10", "pred": "07:10"},  # 0s
        {"expected": "07:10", "pred": "07:15"},  # 5s ok
        {"expected": "07:10", "pred": "07:25"},  # 15s fail
        {"expected": "07:10", "pred": None},     # abstain
        {"expected": "07:10", "pred": "garbage"},# unparseable → fail
    ]
    m = score_match_times(samples, tolerance_sec=10)
    assert m.accuracy_within_tol == 2 / 4      # 2 of 4 non-abstain
    assert m.abstention_rate == 1 / 5
