import json
from unittest.mock import MagicMock
from eval.commentary.judge import (
    judge_commentary, aggregate_commentary_judge_results,
    CommentaryJudgeMetrics, ClassRecall, JUDGE_SYSTEM_PROMPT,
)


def test_judge_commentary_calls_model_and_parses():
    client = MagicMock()
    payload = {
        "factual_accuracy": 4, "event_coverage": 3, "hallucination": False,
        "events_mentioned": ["goal"], "events_missed": [],
        "failure_modes": ["ungrounded_emotion"],
    }
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content=json.dumps(payload)))]
    client.chat.completions.create.return_value = resp

    result = judge_commentary(
        client=client, judge_model="qwen3.6-plus",
        commentary_text="第 1 分钟皇马首开纪录！",
        frame_descriptions=[{"description": "球员庆祝", "event_type": ["goal"]}],
        gt_events={"goal"},
    )
    assert result == payload
    call = client.chat.completions.create.call_args
    assert call.kwargs["temperature"] == 0
    assert call.kwargs["extra_body"] == {"enable_thinking": False}
    assert call.kwargs["messages"][0]["content"] == JUDGE_SYSTEM_PROMPT


def test_judge_commentary_strips_code_fence():
    client = MagicMock()
    body = "```json\n" + json.dumps({
        "factual_accuracy": 5, "event_coverage": 5, "hallucination": False,
        "events_mentioned": [], "events_missed": [], "failure_modes": [],
    }) + "\n```"
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content=body))]
    client.chat.completions.create.return_value = resp
    result = judge_commentary(client=client, judge_model="m",
                              commentary_text="x", frame_descriptions=[], gt_events=set())
    assert result["factual_accuracy"] == 5


def test_aggregate_metrics_basic():
    items = [
        {"primary_event": "goal", "judgment": {
            "factual_accuracy": 5, "event_coverage": 5, "hallucination": False,
            "events_mentioned": ["goal"], "events_missed": [],
            "failure_modes": [],
        }, "gt_events": ["goal"]},
        {"primary_event": "goal", "judgment": {
            "factual_accuracy": 3, "event_coverage": 2, "hallucination": True,
            "events_mentioned": [], "events_missed": ["goal"],
            "failure_modes": ["fabricated_player_name", "missed_critical_event"],
        }, "gt_events": ["goal"]},
        {"primary_event": "foul", "judgment": {
            "factual_accuracy": 4, "event_coverage": 4, "hallucination": False,
            "events_mentioned": ["foul"], "events_missed": [],
            "failure_modes": [],
        }, "gt_events": ["foul"]},
        # empty segment: event_coverage is null, should not count
        {"primary_event": "empty", "judgment": {
            "factual_accuracy": 5, "event_coverage": None, "hallucination": False,
            "events_mentioned": [], "events_missed": [],
            "failure_modes": [],
        }, "gt_events": []},
    ]
    m = aggregate_commentary_judge_results(items)
    assert m.avg_factual_accuracy == (5 + 3 + 4 + 5) / 4
    # event_coverage averaged over only the 3 items with non-null coverage
    assert abs(m.avg_event_coverage - (5 + 2 + 4) / 3) < 1e-9
    assert m.hallucination_rate == 1 / 4
    assert m.per_class_event_recall["goal"].tp == 1
    assert m.per_class_event_recall["goal"].fn == 1
    assert m.per_class_event_recall["goal"].recall == 0.5
    assert m.per_class_event_recall["foul"].tp == 1
    assert m.per_class_event_recall["foul"].fn == 0
    assert m.per_class_event_recall["foul"].recall == 1.0
    assert m.failure_mode_counts["fabricated_player_name"] == 1
    assert m.failure_mode_counts["missed_critical_event"] == 1
    assert m.per_event_type["goal"].avg_factual_accuracy == (5 + 3) / 2
