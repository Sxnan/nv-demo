"""CommentaryConfig: configuration dataclass for the commentary pipeline."""
from __future__ import annotations

import os
from dataclasses import dataclass

from flink_agents.api.resource import ResourceDescriptor, ResourceName

LLM_CONNECTION = "llm_connection"

_BAILIAN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_DEFAULT_FRAME_DESC_MODEL = "qwen3.6-flash"
_DEFAULT_COMMENTARY_MODEL = "qwen3.6-plus"
_DEFAULT_MAX_HISTORY = 16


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
    enable_thinking: bool
    timing_log_path: str = ""
    frame_desc_parallelism: int = 2

    @classmethod
    def from_env(cls) -> "CommentaryConfig":
        """Build CommentaryConfig from environment variables. Raises ValueError for missing required vars."""
        api_key = os.getenv("NV_LLM_API_KEY")
        if not api_key:
            raise ValueError("NV_LLM_API_KEY is required but not set")

        max_history_raw = os.getenv("NV_COMMENTARY_MAX_HISTORY", str(_DEFAULT_MAX_HISTORY))
        try:
            max_history = int(max_history_raw)
        except ValueError:
            raise ValueError(
                f"NV_COMMENTARY_MAX_HISTORY must be an integer, got: {max_history_raw!r}"
            ) from None

        enable_thinking_raw = os.getenv("NV_COMMENTARY_ENABLE_THINKING", "false").lower()
        enable_thinking = enable_thinking_raw in ("1", "true", "yes")

        return cls(
            llm_api_key=api_key,
            llm_base_url=os.getenv("NV_LLM_BASE_URL", _BAILIAN_BASE_URL),
            frame_desc_model=os.getenv("NV_COMMENTARY_FRAME_DESC_MODEL", _DEFAULT_FRAME_DESC_MODEL),
            commentary_model=os.getenv("NV_COMMENTARY_MODEL", _DEFAULT_COMMENTARY_MODEL),
            max_description_history=max_history,
            enable_thinking=enable_thinking,
            timing_log_path=os.getenv("NV_TIMING_LOG_PATH", ""),
            frame_desc_parallelism=int(os.getenv("NV_FRAME_DESC_PARALLELISM", "2")),
        )

    @property
    def model_additional_kwargs(self) -> dict:
        """Extra kwargs passed to the LLM API call (controls thinking mode)."""
        return {"extra_body": {"enable_thinking": self.enable_thinking}}

    def connection_descriptor(self) -> ResourceDescriptor:
        """ResourceDescriptor for the OpenAI-compatible LLM connection."""
        return ResourceDescriptor(
            clazz=ResourceName.ChatModel.OPENAI_CONNECTION,
            api_key=self.llm_api_key,
            api_base_url=self.llm_base_url,
        )
