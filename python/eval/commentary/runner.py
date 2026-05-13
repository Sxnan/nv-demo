from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any

from nv_demo.commentary.commentary_agent import (
    SYSTEM_PROMPT, format_timeline, estimate_segment_duration_s, CHARS_PER_SECOND,
)
from eval.cache import VLMCache

_RETRY_BACKOFFS_SEC = (10, 30, 60, 120)


@dataclass
class CommentaryRunConfig:
    name: str = "commentary"
    model: str = "qwen3.6-plus"
    system_prompt: str = SYSTEM_PROMPT
    additional_kwargs: dict = field(default_factory=lambda: {
        "extra_body": {"enable_thinking": False},
    })


def commentary_cache_key(*, model: str, system_prompt: str,
                         frame_descriptions: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(b"\0")
    h.update(system_prompt.encode())
    h.update(b"\0")
    h.update(json.dumps(frame_descriptions, sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()


def _build_user_message(frame_descriptions: list[dict[str, Any]],
                        segment_start_ts: str, segment_end_ts: str) -> str:
    """Build the user message for high-signal segments. Low-signal segments
    are short-circuited by generate_commentary and never reach this function."""
    timeline = format_timeline(frame_descriptions)
    duration_s = estimate_segment_duration_s(segment_start_ts, segment_end_ts, frame_descriptions)
    target_chars = int(duration_s * CHARS_PER_SECOND)
    char_min = int(target_chars * 0.8)
    char_max = int(target_chars * 1.2)
    length_hint = (
        f"\n\n本段视频时长约 {duration_s:.0f} 秒，"
        f"请将解说词控制在 {char_min}-{char_max} 个中文字符之间（约 {target_chars} 字）。"
    )
    return timeline + length_hint


def _is_low_signal(frame_descriptions: list[dict[str, Any]]) -> bool:
    """True when no frame in this segment has an event_type set."""
    return not any(fd.get("event_type") for fd in frame_descriptions)


def generate_commentary(
    *,
    client,
    config: CommentaryRunConfig,
    frame_descriptions: list[dict[str, Any]],
    segment_start_ts: str,
    segment_end_ts: str,
    cache: VLMCache,
    short_circuit: bool = True,
) -> str:
    # Short-circuit low-signal segments — no LLM call.
    # Mirrors production CommentaryAgent._generate_action's short-circuit.
    # Pass short_circuit=False to disable (for ablation comparisons).
    if short_circuit and _is_low_signal(frame_descriptions):
        return ""

    key = commentary_cache_key(
        model=config.model,
        system_prompt=config.system_prompt,
        frame_descriptions=frame_descriptions,
    )
    cached = cache.get(key)
    if cached is not None:
        return cached[0]["text"]

    user_message = _build_user_message(frame_descriptions, segment_start_ts, segment_end_ts)

    last_exc: Exception | None = None
    for i, backoff in enumerate((0,) + _RETRY_BACKOFFS_SEC):
        if backoff:
            print(f"[commentary] retrying after {type(last_exc).__name__} "
                  f"(attempt {i + 1}, sleep {backoff}s)", flush=True)
            time.sleep(backoff)
        try:
            resp = client.chat.completions.create(
                model=config.model,
                messages=[
                    {"role": "system", "content": config.system_prompt},
                    {"role": "user", "content": user_message},
                ],
                **config.additional_kwargs,
            )
            text = resp.choices[0].message.content
            cache.put(key, [{"text": text}])
            return text
        except Exception as e:
            last_exc = e
    raise RuntimeError(
        f"generate_commentary failed after {1 + len(_RETRY_BACKOFFS_SEC)} attempts"
    ) from last_exc
