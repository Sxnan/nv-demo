"""CommentaryConfig: configuration dataclass for the commentary pipeline."""
from __future__ import annotations

import os
from dataclasses import dataclass

from flink_agents.api.resource import ResourceDescriptor, ResourceName

LLM_CONNECTION = "llm_connection"

_BAILIAN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_DEFAULT_FRAME_DESC_MODEL = "qwen3.6-flash"
_DEFAULT_COMMENTARY_MODEL = "qwen3.6-plus"
_DEFAULT_VERIFIER_MODEL = "qwen3.6-plus"
_DEFAULT_MAX_HISTORY = 5
_DEFAULT_PREV_SEGMENTS = 5
_DEFAULT_PREV_SEGMENT_TOP_K = 5


def _parse_positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got: {raw!r}") from None
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got: {value}")
    return value


@dataclass
class CommentaryConfig:
    """Runtime configuration for the commentary pipeline.

    Construct via from_env() at job startup; pass to generate_commentary()
    and individual agents. No module reads env vars directly.
    """

    llm_api_key: str
    llm_base_url: str
    frame_desc_model: str
    commentary_model: str
    max_description_history: int
    prev_segments_size: int
    prev_segment_top_k: int
    enable_thinking: bool
    timing_log_path: str = ""
    frame_desc_parallelism: int = 2
    # Commentary fact-check verifier. Runs after commentary generation.
    # If disabled, commentary is emitted verbatim. If enabled, an extra
    # LLM call decides whether the commentary is grounded; if not, the
    # output is replaced with empty string.
    verifier_enabled: bool = True
    verifier_model: str = _DEFAULT_VERIFIER_MODEL

    @classmethod
    def from_env(cls) -> "CommentaryConfig":
        """Build CommentaryConfig from environment variables. Raises ValueError for missing required vars."""
        api_key = os.getenv("NV_LLM_API_KEY")
        if not api_key:
            raise ValueError("NV_LLM_API_KEY is required but not set")

        enable_thinking_raw = os.getenv("NV_COMMENTARY_ENABLE_THINKING", "false").lower()
        enable_thinking = enable_thinking_raw in ("1", "true", "yes")

        verifier_enabled_raw = os.getenv("NV_COMMENTARY_VERIFIER_ENABLED", "true").lower()
        verifier_enabled = verifier_enabled_raw in ("1", "true", "yes")

        return cls(
            llm_api_key=api_key,
            llm_base_url=os.getenv("NV_LLM_BASE_URL", _BAILIAN_BASE_URL),
            frame_desc_model=os.getenv("NV_COMMENTARY_FRAME_DESC_MODEL", _DEFAULT_FRAME_DESC_MODEL),
            commentary_model=os.getenv("NV_COMMENTARY_MODEL", _DEFAULT_COMMENTARY_MODEL),
            max_description_history=_parse_positive_int_env(
                "NV_COMMENTARY_MAX_HISTORY", _DEFAULT_MAX_HISTORY
            ),
            prev_segments_size=_parse_positive_int_env(
                "NV_COMMENTARY_PREV_SEGMENTS", _DEFAULT_PREV_SEGMENTS
            ),
            prev_segment_top_k=_parse_positive_int_env(
                "NV_COMMENTARY_PREV_SEGMENT_TOP_K", _DEFAULT_PREV_SEGMENT_TOP_K
            ),
            enable_thinking=enable_thinking,
            timing_log_path=os.getenv("NV_TIMING_LOG_PATH", ""),
            frame_desc_parallelism=int(os.getenv("NV_FRAME_DESC_PARALLELISM", "2")),
            verifier_enabled=verifier_enabled,
            verifier_model=os.getenv("NV_COMMENTARY_VERIFIER_MODEL", _DEFAULT_VERIFIER_MODEL),
        )

    @property
    def model_additional_kwargs(self) -> dict:
        """Extra kwargs for commentary LLM calls (controls thinking mode).

        Commentary uses the API default temperature for natural-sounding,
        slightly varied output.
        """
        return {"extra_body": {"enable_thinking": self.enable_thinking}}

    @property
    def frame_desc_additional_kwargs(self) -> dict:
        """Extra kwargs for frame description VLM calls.

        Same as commentary kwargs plus temperature=0 to make the structured
        event_type / scene_type / description output deterministic. The
        downstream patcher (event_type_patcher) and offline eval both depend
        on stable VLM output to produce comparable results.
        """
        return {"temperature": 0, "extra_body": {"enable_thinking": self.enable_thinking}}

    def connection_descriptor(self) -> ResourceDescriptor:
        """ResourceDescriptor for the OpenAI-compatible LLM connection."""
        return ResourceDescriptor(
            clazz=ResourceName.ChatModel.OPENAI_CONNECTION,
            api_key=self.llm_api_key,
            api_base_url=self.llm_base_url,
        )
