import json
from unittest.mock import MagicMock
from eval.metrics.description_judge import judge_description, aggregate_judge_results


def test_judge_description_calls_model_and_parses_json():
    client = MagicMock()
    payload = {
        "factual_accuracy": 4, "entity_specificity": 3,
        "hallucination": False, "reference_alignment": 4,
        "failure_modes": ["generic_filler"],
    }
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content=json.dumps(payload)))]
    client.chat.completions.create.return_value = resp

    result = judge_description(
        client, judge_model="qwen3.6-plus",
        event={"type": "goal", "raw_label": "Goal", "team": "away", "time": "2 - 07:10"},
        reference_caption="Lewandowski penalty",
        model_descriptions=[{"frame_offset_ms": 0, "description": "...", "event_type": ["goal"], "scene_type": "live"}],
    )
    assert result == payload
    assert client.chat.completions.create.call_count == 1


def test_aggregate_judge_results_averages_and_counts():
    items = [
        {"event_type": "goal", "judgment": {"factual_accuracy": 5, "entity_specificity": 4,
                                             "hallucination": False, "reference_alignment": 5,
                                             "failure_modes": []}},
        {"event_type": "goal", "judgment": {"factual_accuracy": 3, "entity_specificity": 3,
                                             "hallucination": True, "reference_alignment": None,
                                             "failure_modes": ["wrong_team", "generic_filler"]}},
    ]
    m = aggregate_judge_results(items)
    assert m.avg_factual_accuracy == 4.0
    assert m.avg_entity_specificity == 3.5
    assert m.hallucination_rate == 0.5
    # reference_alignment disabled (caption.json reference timing unreliable, see judge code)
    assert m.avg_reference_alignment == 0.0
    # wrong_team is filtered out for the same reason (judge compares against mistimed reference)
    assert "wrong_team" not in m.failure_mode_counts
    assert m.failure_mode_counts["generic_filler"] == 1
    assert m.per_event_type["goal"].avg_factual_accuracy == 4.0
