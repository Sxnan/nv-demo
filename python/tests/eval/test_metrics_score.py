from eval.metrics.score import score_score_strings


def test_score_score_strings_exact_match_and_ambiguity():
    samples = [
        {"expected": "0-0", "pred": "0-0",  "ambiguous": False},
        {"expected": "1-1", "pred": "1-1",  "ambiguous": False},
        {"expected": "1-1", "pred": "0-1",  "ambiguous": False},
        {"expected": "1-2", "pred": None,   "ambiguous": False},
        {"expected": "1-2", "pred": "1-1",  "ambiguous": True},   # excluded
    ]
    m = score_score_strings(samples)
    assert m.exact_accuracy == 2 / 3  # 3 non-ambiguous non-abstain, 2 correct
    assert m.abstention_rate == 1 / 4  # 1 abstain of 4 non-ambiguous samples
