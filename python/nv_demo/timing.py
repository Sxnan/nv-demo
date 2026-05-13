# -*- coding: utf-8 -*-
"""Shared timing utility for pipeline stage instrumentation."""

from __future__ import annotations

import json
import os
import time
from typing import Optional


def log_timing(
    segment_id: str,
    stage: str,
    elapsed_s: float,
    timing_log_path: str,
    extra: Optional[dict] = None,
) -> None:
    """Write timing record to JSONL file and print to console.

    Both `started_at` and `finished_at` are epoch seconds (float, ms precision).
    They let downstream analysis reconstruct the inter-stage gaps that
    `elapsed_s` alone hides — e.g. Beam SDK serialization, network shuffle,
    operator mailbox queue waits.

    Args:
        segment_id: 段落标识
        stage: 阶段名称（如 tts_text_adjust / tts_synthesize / tts_error）
        elapsed_s: 耗时（秒）
        timing_log_path: JSONL 日志文件路径
        extra: 可选的额外字段（如 TTS 错误详情），会合并到 JSON 记录中
    """
    finished_at = time.time()
    started_at = finished_at - elapsed_s
    record_dict = {
        "segment_id": segment_id,
        "stage": stage,
        "elapsed_s": round(elapsed_s, 2),
        "started_at": round(started_at, 3),
        "finished_at": round(finished_at, 3),
    }
    if extra:
        record_dict.update(extra)
    record = json.dumps(record_dict, ensure_ascii=False)
    print(
        f"[timing] {stage} seg={segment_id[:8]}... "
        f"elapsed={elapsed_s:.2f}s finished_at={finished_at:.3f}"
    )
    if timing_log_path:
        os.makedirs(os.path.dirname(timing_log_path) or ".", exist_ok=True)
        with open(timing_log_path, "a", encoding="utf-8") as f:
            f.write(record + "\n")
            f.flush()
