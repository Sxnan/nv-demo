from eval.metrics.event_type import score_event_types


def test_score_event_types_per_class_metrics():
    samples = [
        # segment 1: gt={goal}, pred={goal}  → TP for goal
        {"category": "event", "gt": {"goal"}, "pred": {"goal"}},
        # segment 2: gt={attack}, pred={attack, foul}  → TP attack, FP foul
        {"category": "event", "gt": {"attack"}, "pred": {"attack", "foul"}},
        # segment 3: gt={dead_ball}, pred=set()  → FN dead_ball
        {"category": "event", "gt": {"dead_ball"}, "pred": set()},
        # segment 4: gt=set(), pred={goal}  → FP goal (hallucination)
        {"category": "empty", "gt": set(), "pred": {"goal"}},
        # segment 5: gt=set(), pred=set()  → clean empty
        {"category": "empty", "gt": set(), "pred": set()},
    ]
    m = score_event_types(samples)
    assert m.per_class["goal"].tp == 1
    assert m.per_class["goal"].fp == 1
    assert m.per_class["goal"].fn == 0
    assert m.per_class["attack"].tp == 1
    assert m.per_class["foul"].fp == 1
    assert m.per_class["dead_ball"].fn == 1
    assert m.hallucination_rate_on_empty == 0.5   # 1 of 2 empty segments hallucinated
    assert m.micro_avg.tp == 2
    assert m.micro_avg.fp == 2
    assert m.micro_avg.fn == 1
