from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

JUDGE_SYSTEM_PROMPT = """你是体育解说质量评审。你将收到三类输入：
1. frame_descriptions: 视频帧的客观描述（视觉事实 truth source）
2. gt_events: 该 segment 中应该被提及的真实事件类别
3. commentary_text: 模型生成的解说词

按下表评分，**只输出 JSON 对象**，不要任何解释。

字段：
- factual_accuracy: 1-5 整数。commentary 完全基于 frame_descriptions 中事实的程度。
                     5 = 完全 grounded，1 = 大量外推/编造。
- event_coverage: 1-5 整数。commentary 是否提到了 gt_events。
                  5 = 全部关键事件都提到；1 = 关键事件全漏。
                  如果 gt_events 为空，填 null。
- hallucination: true / false。commentary 是否包含 frame_descriptions 中没有的具体事实
                  （球员名、比分、动作细节等）。
- events_mentioned: 字符串数组。commentary 实际提到了哪些事件类别。
                     取值范围：goal / attack / foul / dead_ball / substitution / kickoff / halftime
                     做语义匹配判断（"破门"/"破网"/"球进了" 都算 goal mention）。
- events_missed: 字符串数组。gt_events 中没被 commentary 提及的类别。
- failure_modes: 字符串数组，从下列枚举中选 0~多个：
                  fabricated_player_name, fabricated_score, fabricated_event,
                  wrong_team_attribution, wrong_player_attribution,
                  ungrounded_emotion, missed_critical_event

允许：情绪语言（"精彩"）、节奏词、合理推断（"显得失望"）。
不允许：球员姓名（除非 frame description 里写了）、具体比分（除非 frame 看到 scoreboard）、未发生的事件。"""


def judge_commentary(
    *,
    client,
    judge_model: str,
    commentary_text: str,
    frame_descriptions: list[dict[str, Any]],
    gt_events: set[str],
) -> dict[str, Any]:
    user_payload = {
        "frame_descriptions": [
            {"frame_seq": fd.get("frame_seq"), "offset_ms": fd.get("offset_ms"),
             "description": fd.get("description"),
             "event_type": fd.get("event_type"), "scene_type": fd.get("scene_type")}
            for fd in frame_descriptions
        ],
        "gt_events": sorted(gt_events),
        "commentary_text": commentary_text,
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
class ClassRecall:
    tp: int = 0
    fn: int = 0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0


@dataclass
class CommentaryJudgeMetrics:
    avg_factual_accuracy: float = 0.0
    avg_event_coverage: float = 0.0
    hallucination_rate: float = 0.0
    per_class_event_recall: dict[str, ClassRecall] = field(default_factory=dict)
    failure_mode_counts: dict[str, int] = field(default_factory=dict)
    per_event_type: dict[str, "CommentaryJudgeMetrics"] = field(default_factory=dict)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _aggregate(items: list[dict]) -> CommentaryJudgeMetrics:
    fact = [it["judgment"]["factual_accuracy"] for it in items
            if it["judgment"].get("factual_accuracy") is not None]
    cov = [it["judgment"]["event_coverage"] for it in items
           if it["judgment"].get("event_coverage") is not None]
    halu = [1 if it["judgment"].get("hallucination") else 0 for it in items]

    per_class: dict[str, ClassRecall] = {}
    for it in items:
        gt = set(it.get("gt_events") or [])
        mentioned = set(it["judgment"].get("events_mentioned") or [])
        for cls in gt:
            r = per_class.setdefault(cls, ClassRecall())
            if cls in mentioned:
                r.tp += 1
            else:
                r.fn += 1

    fm = Counter()
    for it in items:
        fm.update(it["judgment"].get("failure_modes") or [])

    return CommentaryJudgeMetrics(
        avg_factual_accuracy=_mean(fact),
        avg_event_coverage=_mean(cov),
        hallucination_rate=_mean(halu),
        per_class_event_recall=per_class,
        failure_mode_counts=dict(fm),
    )


def aggregate_commentary_judge_results(items: list[dict]) -> CommentaryJudgeMetrics:
    overall = _aggregate(items)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_type[it.get("primary_event", "empty")].append(it)
    overall.per_event_type = {k: _aggregate(v) for k, v in by_type.items()}
    return overall
