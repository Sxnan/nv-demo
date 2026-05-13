from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from openai import OpenAI

from eval.data_loader import load_all
from eval.segment_builder import EvalSegment, build_score_timeline
from eval.ground_truth import (
    events_in_segment, active_camera_at, expected_clock, expected_score, is_score_ambiguous,
)
from eval.frame_io import extract_half_frames_cached, frames_in_segment_window
from eval.cache import VLMCache
from eval.runner import EvalRunConfig, evaluate_segment
from eval.metrics.event_type import score_event_types
from eval.metrics.scene_type import score_scene_types
from eval.metrics.match_time import score_match_times
from eval.metrics.score import score_score_strings
from eval.metrics.description_judge import judge_description, aggregate_judge_results, JUDGE_SYSTEM_PROMPT
from eval.reporting.markdown import render_markdown_report
from eval.reporting.failures import (
    render_event_type_misses, render_scene_type_confusion, render_match_time_outliers,
)


def _load_segments(data_dir: Path) -> list[EvalSegment]:
    out = []
    for line in (data_dir / "eval_segments.jsonl").read_text().splitlines():
        d = json.loads(line)
        out.append(EvalSegment(
            half=d["half"], start_ms=d["start_ms"], end_ms=d["end_ms"],
            video_path=Path(d["video_path"]), category=d["category"],
        ))
    return out


def _load_convention(data_dir: Path) -> str:
    p = data_dir / "clock_convention.json"
    if not p.exists():
        return "continuous"
    return json.loads(p.read_text())["convention"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--resource-dir", default="../resource")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--cache-dir", default=".cache")
    p.add_argument("--frame-cache", default=".framecache")
    p.add_argument("--output-dir", default="output")
    p.add_argument("--model", default=os.getenv("EVAL_MODEL", "qwen3.6-flash"))
    p.add_argument("--judge-model", default=os.getenv("EVAL_JUDGE_MODEL", "qwen3.6-plus"))
    p.add_argument("--limit", type=int, default=None, help="limit segments (debug)")
    p.add_argument("--skip-judge", action="store_true", help="skip description LLM-as-judge")
    p.add_argument("--prompt-file", default=None, help="override SYSTEM_PROMPT with file contents")
    p.add_argument("--no-replay-gate", action="store_true",
                   help="disable post-hoc gate that nullifies event_type when scene_type != live")
    args = p.parse_args()

    resource = Path(args.resource_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.output_dir).resolve() / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(api_key=os.environ["BAILIAN_APIKEY"],
                    base_url=os.getenv("BAILIAN_BASE_URL",
                        "https://dashscope.aliyuncs.com/compatible-mode/v1"),
                    max_retries=5, timeout=120.0)
    cache = VLMCache(Path(args.cache_dir))
    judge_cache = VLMCache(Path(args.cache_dir) / "judge")

    bundle = load_all(resource)
    timeline = build_score_timeline(bundle.v2)
    convention = _load_convention(data_dir)
    segments = _load_segments(data_dir)
    if args.limit:
        segments = segments[:args.limit]

    cfg = EvalRunConfig(name=args.name, model=args.model)
    if args.prompt_file:
        cfg.system_prompt = Path(args.prompt_file).read_text()
        print(f"[run_eval] using prompt override from {args.prompt_file} "
              f"({len(cfg.system_prompt)} chars)")
    half_frames: dict[int, list[dict]] = {
        h: extract_half_frames_cached(resource / f"{h}_720p.mp4", cache_dir=Path(args.frame_cache))
        for h in (1, 2)
    }

    event_samples: list[dict] = []
    scene_samples: list[dict] = []
    time_samples: list[dict] = []
    score_samples: list[dict] = []
    per_seg_dump: list[dict] = []
    judge_items: list[dict] = []
    cache_hits = 0
    cache_total = 0
    misses: list[dict] = []
    time_outliers: list[dict] = []

    for seg in segments:
        frames = frames_in_segment_window(half_frames[seg.half],
                                          start_ms=seg.start_ms, end_ms=seg.end_ms)
        key = cache.key(model=cfg.model, system_prompt=cfg.system_prompt,
                        frames=frames, additional_kwargs=cfg.additional_kwargs)
        was_cached = cache.get(key) is not None
        cache_total += 1
        if was_cached:
            cache_hits += 1

        result = evaluate_segment(seg, frames, client=client, config=cfg, cache=cache)

        if not args.no_replay_gate:
            for r in result:
                if r.get("scene_type") in ("replay", "celebration", "stats_overlay"):
                    r["event_type"] = None

        gt_events = events_in_segment(seg, bundle.v2)
        pred_events: set[str] = set()
        for r in result:
            for e in (r.get("event_type") or []):
                pred_events.add(e)
        event_samples.append({"category": seg.category, "gt": gt_events, "pred": pred_events})

        if gt_events and not gt_events.issubset(pred_events):
            misses.append({
                "segment_id": seg.segment_id,
                "gt_only": sorted(gt_events - pred_events),
                "frames": [{"description": r.get("description", "")} for r in result[:3]],
            })

        for r in result:
            local_offset = r.get("offset_ms", 0)
            global_pos = seg.start_ms + local_offset
            gt_scene = active_camera_at(seg.half, global_pos, bundle.cameras)
            scene_samples.append({"gt": gt_scene, "pred": r.get("scene_type")})

            exp_clock = expected_clock(seg.half, global_pos, convention=convention)
            time_samples.append({"expected": exp_clock, "pred": r.get("match_time"),
                                 "segment_id": seg.segment_id})

            ambig = is_score_ambiguous(half=seg.half, position_ms=global_pos, timeline=timeline)
            exp_score = expected_score(half=seg.half, position_ms=global_pos, timeline=timeline)
            score_samples.append({"expected": exp_score, "pred": r.get("score"), "ambiguous": ambig})

        per_seg_dump.append({"segment_id": seg.segment_id, "category": seg.category,
                             "gt_events": sorted(gt_events), "pred_events": sorted(pred_events),
                             "result": result})

    # judge pass
    if not args.skip_judge:
        caption_by_key = {(c.half, c.position_ms // 1000): c.description_text
                          for c in bundle.captions if c.description_text}
        for seg in segments:
            if seg.category != "event":
                continue
            v2_in_seg = [e for e in bundle.v2 if e.half == seg.half
                         and seg.start_ms - 1000 <= e.position_ms <= seg.end_ms + 1000]
            if not v2_in_seg:
                continue
            primary = max(v2_in_seg, key=lambda e: 0 if e.mapped_event_type == "dead_ball" else 1)
            ref = None
            for delta in range(-10, 11):
                ref = caption_by_key.get((primary.half, primary.position_ms // 1000 + delta))
                if ref:
                    break
            frames = frames_in_segment_window(half_frames[seg.half],
                                              start_ms=seg.start_ms, end_ms=seg.end_ms)
            descs = evaluate_segment(seg, frames, client=client, config=cfg, cache=cache)
            import hashlib as _h
            vlm_prompt_hash = _h.sha256(cfg.system_prompt.encode()).hexdigest()[:12]
            judge_key = judge_cache.key(
                model=args.judge_model, system_prompt=JUDGE_SYSTEM_PROMPT,
                frames=frames,
                additional_kwargs={
                    "event_id": seg.segment_id,
                    "thinking": "off",
                    "vlm_prompt": vlm_prompt_hash,
                },
            )
            cached = judge_cache.get(judge_key)
            if cached:
                judgment = cached[0]
            else:
                judgment = judge_description(
                    client, judge_model=args.judge_model,
                    event={"type": primary.mapped_event_type, "raw_label": primary.raw_label,
                           "team": primary.team,
                           "time": f"{primary.half} - {primary.position_ms // 60000:02d}:"
                                   f"{(primary.position_ms // 1000) % 60:02d}"},
                    reference_caption=ref, model_descriptions=descs,
                )
                judge_cache.put(judge_key, [judgment])
            judge_items.append({"event_type": primary.mapped_event_type, "judgment": judgment,
                                "segment_id": seg.segment_id})

    et = score_event_types(event_samples)
    st = score_scene_types(scene_samples)
    mt = score_match_times(time_samples)
    sc = score_score_strings(score_samples)
    dsc = aggregate_judge_results(judge_items) if judge_items else None
    from eval.metrics.description_judge import DescriptionMetrics
    if dsc is None:
        dsc = DescriptionMetrics()

    n_frames = sum(len(frames_in_segment_window(half_frames[seg.half],
                       start_ms=seg.start_ms, end_ms=seg.end_ms)) for seg in segments)
    cache_hit_rate = cache_hits / cache_total if cache_total else 0.0

    md = render_markdown_report(
        run_name=args.name, model=args.model, judge_model=args.judge_model,
        n_segments=len(segments), n_frames=n_frames, cache_hit_rate=cache_hit_rate,
        event_type=et, scene_type=st, match_time=mt, score=sc, description=dsc,
    )
    (out_dir / "report.md").write_text(md)

    scene_type_dict = asdict(st)
    scene_type_dict["confusion"] = {f"{gt}->{pred}": n
                                     for (gt, pred), n in st.confusion.items()}
    score_dict = asdict(sc)
    score_dict["confusion"] = {f"{exp}->{pred}": n
                                for (exp, pred), n in sc.confusion.items()}
    report_json = {
        "name": args.name, "model": args.model,
        "n_segments": len(segments), "n_frames": n_frames,
        "cache_hit_rate": cache_hit_rate,
        "event_type": {"micro_avg": asdict(et.micro_avg),
                        "per_class": {k: asdict(v) for k, v in et.per_class.items()},
                        "hallucination_rate_on_empty": et.hallucination_rate_on_empty},
        "scene_type": scene_type_dict,
        "match_time": asdict(mt),
        "score": score_dict,
        "description": {"avg_factual_accuracy": dsc.avg_factual_accuracy,
                         "avg_entity_specificity": dsc.avg_entity_specificity,
                         "hallucination_rate": dsc.hallucination_rate,
                         "avg_reference_alignment": dsc.avg_reference_alignment,
                         "failure_mode_counts": dsc.failure_mode_counts},
    }
    (out_dir / "report.json").write_text(json.dumps(report_json, default=str, ensure_ascii=False, indent=2))

    (out_dir / "per_segment.jsonl").write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in per_seg_dump))

    failures = out_dir / "failures"
    failures.mkdir(exist_ok=True)
    (failures / "event_type_misses.md").write_text(render_event_type_misses(misses))
    (failures / "scene_type_confusion.md").write_text(render_scene_type_confusion(st.confusion))
    (failures / "match_time_outliers.md").write_text(
        render_match_time_outliers(mt.failure_examples))

    print(f"\n✓ Report written to {out_dir}")
    print(f"  event_type micro-F1: {et.micro_avg.f1:.3f}")
    print(f"  scene_type accuracy: {st.accuracy:.3f}")
    print(f"  match_time ±10s:     {mt.accuracy_within_tol:.3f}")
    print(f"  score exact:         {sc.exact_accuracy:.3f}")
    if judge_items:
        print(f"  desc factual avg:    {dsc.avg_factual_accuracy:.2f}/5")
        print(f"  desc hallucination:  {dsc.hallucination_rate:.1%}")
    print(f"  cache hit rate:      {cache_hit_rate:.0%}")


if __name__ == "__main__":
    main()
