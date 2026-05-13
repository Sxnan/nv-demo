from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from nv_demo.commentary.frame_description_udf import SYSTEM_PROMPT, describe_frames_batch
from eval.cache import VLMCache
from eval.segment_builder import EvalSegment

_RETRY_BACKOFFS_SEC = (10, 30, 60, 120)


@dataclass
class EvalRunConfig:
    name: str
    model: str = "qwen3.6-flash"
    system_prompt: str = SYSTEM_PROMPT
    additional_kwargs: dict = field(default_factory=lambda: {
        "temperature": 0,
        "extra_body": {"enable_thinking": False},
    })
    sample_seed: int = 42
    parallelism: int = 2


def evaluate_segment(
    seg: EvalSegment,
    frames: list[dict[str, Any]],
    *,
    client,
    config: EvalRunConfig,
    cache: VLMCache,
) -> list[dict[str, Any]]:
    if not frames:
        return []
    key = cache.key(
        model=config.model,
        system_prompt=config.system_prompt,
        frames=frames,
        additional_kwargs=config.additional_kwargs,
    )
    cached = cache.get(key)
    if cached is not None:
        return cached

    last_exc: Exception | None = None
    for i, backoff in enumerate((0,) + _RETRY_BACKOFFS_SEC):
        if backoff:
            print(f"[runner] retrying segment {seg.segment_id} after "
                  f"{type(last_exc).__name__} (attempt {i + 1}, sleep {backoff}s)",
                  flush=True)
            time.sleep(backoff)
        try:
            result = describe_frames_batch(
                client, config.model, frames, config.additional_kwargs,
                system_prompt=config.system_prompt, parallelism=config.parallelism,
            )
            cache.put(key, result)
            return result
        except Exception as e:
            last_exc = e
    raise RuntimeError(
        f"evaluate_segment {seg.segment_id} failed after "
        f"{1 + len(_RETRY_BACKOFFS_SEC)} attempts"
    ) from last_exc
