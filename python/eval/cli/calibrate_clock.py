from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from openai import OpenAI

from eval.frame_io import extract_half_frames_cached, frames_in_segment_window
from eval.ground_truth import expected_clock
from nv_demo.commentary.frame_description_udf import describe_frames_batch

_CALIB_PROMPT = (
    "你只需回答画面上记分牌/计时器显示的时间，格式 MM:SS，看不清就回答 null。"
    "不要解释，不要 JSON。"
)


def _parse_mmss(s: str) -> int | None:
    m = re.search(r"(\d{1,3}):(\d{2})", s or "")
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resource-dir", default="../resource")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--frame-cache", default=".framecache")
    p.add_argument("--frames", type=int, default=5)
    p.add_argument("--model", default=os.getenv("EVAL_MODEL", "qwen3.6-flash"))
    args = p.parse_args()

    client = OpenAI(api_key=os.environ["BAILIAN_APIKEY"],
                    base_url=os.getenv("BAILIAN_BASE_URL",
                        "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    resource = Path(args.resource_dir).resolve()

    sample_points = [(1, 10 * 60 * 1000), (1, 30 * 60 * 1000),
                      (2, 5 * 60 * 1000), (2, 25 * 60 * 1000),
                      (2, 40 * 60 * 1000)][:args.frames]

    total_continuous = 0
    total_half_resetting = 0
    n_evaluated = 0
    raws: list[dict] = []

    for half, pos_ms in sample_points:
        video = resource / f"{half}_720p.mp4"
        frames_all = extract_half_frames_cached(video, cache_dir=Path(args.frame_cache))
        frames = frames_in_segment_window(frames_all, start_ms=pos_ms, end_ms=pos_ms + 1000)[:1]
        if not frames:
            continue
        result = describe_frames_batch(
            client, args.model, frames,
            {"temperature": 0, "extra_body": {"enable_thinking": False}},
            system_prompt=_CALIB_PROMPT, parallelism=1,
        )
        pred_str = result[0].get("description") if result else None
        pred_sec = _parse_mmss(pred_str or "")
        raws.append({"half": half, "position_ms": pos_ms, "pred_str": pred_str})
        if pred_sec is None:
            continue
        cont = _parse_mmss(expected_clock(half, pos_ms, convention="continuous"))
        half_rst = _parse_mmss(expected_clock(half, pos_ms, convention="half-resetting"))
        total_continuous += abs(pred_sec - cont)
        total_half_resetting += abs(pred_sec - half_rst)
        n_evaluated += 1

    if n_evaluated == 0:
        convention = "continuous"
    else:
        convention = "continuous" if total_continuous <= total_half_resetting else "half-resetting"

    out = Path(args.data_dir) / "clock_convention.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "convention": convention,
        "n_evaluated": n_evaluated,
        "total_offset_continuous_sec": total_continuous,
        "total_offset_half_resetting_sec": total_half_resetting,
        "raws": raws,
    }, indent=2))
    print(f"convention = {convention} (continuous={total_continuous}s, "
          f"half-resetting={total_half_resetting}s, n={n_evaluated})")


if __name__ == "__main__":
    main()
