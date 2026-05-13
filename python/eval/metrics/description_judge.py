from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

JUDGE_SYSTEM_PROMPT = """你是体育视频解说质量评审。
给定: (1) 事件类型与时间, (2) 参考解说文本（可能为空）, (3) 模型对该 segment 的逐帧 description。
按下表评分，只输出 JSON 对象，不要解释。

字段:
- factual_accuracy: 1-5 整数
- entity_specificity: 1-5 整数
- hallucination: true / false
- reference_alignment: 1-5 整数；参考文本为空时填 null
- failure_modes: 字符串数组，从 ["mistimed_replay_as_event", "wrong_team", "missed_goal_action", "generic_filler", "json_corrupt"] 中选 0~多个
"""


def judge_description(
    client,
    *,
    judge_model: str,
    event: dict,
    reference_caption: str | None,
    model_descriptions: list[dict],
) -> dict[str, Any]:
    user_payload = {
        "event": event,
        "reference_caption": reference_caption,
        "model_output": [
            {"frame_offset_ms": d.get("offset_ms", d.get("frame_offset_ms")),
             "description": d.get("description"),
             "event_type": d.get("event_type"),
             "scene_type": d.get("scene_type")}
            for d in model_descriptions
        ],
    }
    resp = client.chat.completions.create(
        model=judge_model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        temperature=0,
        extra_body={"enable_thinking": False},
    )
    text = resp.choices[0].message.content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?|```$", "", text, flags=re.MULTILINE).strip()
    return json.loads(text)


@dataclass
class DescriptionMetrics:
    avg_factual_accuracy: float = 0.0
    avg_entity_specificity: float = 0.0
    hallucination_rate: float = 0.0
    avg_reference_alignment: float = 0.0
    failure_mode_counts: dict[str, int] = field(default_factory=dict)
    per_event_type: dict[str, "DescriptionMetrics"] = field(default_factory=dict)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _aggregate(judgments: list[dict]) -> DescriptionMetrics:
    fact = [j["factual_accuracy"] for j in judgments]
    spec = [j["entity_specificity"] for j in judgments]
    halu = [1 if j["hallucination"] else 0 for j in judgments]
    fm = Counter()
    for j in judgments:
        # wrong_team is unreliable: caption.json reference timestamps lag v2 by 5-40s,
        # so the judge often compares model description against a different event.
        modes = [m for m in j.get("failure_modes", []) if m != "wrong_team"]
        fm.update(modes)
    return DescriptionMetrics(
        avg_factual_accuracy=_mean(fact),
        avg_entity_specificity=_mean(spec),
        hallucination_rate=_mean(halu),
        avg_reference_alignment=0.0,  # disabled: reference timing is unreliable
        failure_mode_counts=dict(fm),
    )


def aggregate_judge_results(items: list[dict]) -> DescriptionMetrics:
    overall = _aggregate([it["judgment"] for it in items])
    by_type: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_type[it["event_type"]].append(it["judgment"])
    overall.per_event_type = {k: _aggregate(v) for k, v in by_type.items()}
    return overall
