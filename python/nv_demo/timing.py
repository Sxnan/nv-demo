# -*- coding: utf-8 -*-
"""Shared timing utility for pipeline stage instrumentation."""

import json
import os


def log_timing(segment_id: str, stage: str, elapsed_s: float, timing_log_path: str) -> None:
    """Write timing record to JSONL file and print to console."""
    record = json.dumps({"segment_id": segment_id, "stage": stage, "elapsed_s": round(elapsed_s, 2)})
    print(f"[timing] {stage} seg={segment_id[:8]}... {elapsed_s:.2f}s")
    if timing_log_path:
        os.makedirs(os.path.dirname(timing_log_path) or ".", exist_ok=True)
        with open(timing_log_path, "a", encoding="utf-8") as f:
            f.write(record + "\n")
            f.flush()
