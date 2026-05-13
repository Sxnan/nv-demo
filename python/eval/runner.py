from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from nv_demo.commentary.frame_description_udf import SYSTEM_PROMPT, describe_frames_batch
from eval.cache import VLMCache
from eval.segment_builder import EvalSegment


@dataclass
class EvalRunConfig:
    name: str
    model: str = "qwen3.6-flash"
    system_prompt: str = SYSTEM_PROMPT
    additional_kwargs: dict = field(default_factory=lambda: {"temperature": 0})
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

    result = describe_frames_batch(
        client, config.model, frames, config.additional_kwargs,
        system_prompt=config.system_prompt, parallelism=config.parallelism,
    )
    cache.put(key, result)
    return result
