from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from openai import OpenAI

from eval.data_loader import load_all
from eval.segment_builder import EvalSegment
from eval.ground_truth import events_in_segment
from eval.cache import VLMCache
from eval.commentary.runner import CommentaryRunConfig, generate_commentary
from eval.commentary.judge import judge_commentary, aggregate_commentary_judge_results
from eval.reporting.commentary_markdown import render_commentary_report
from eval.commentary.programmatic_metrics import (
    compute_silence_rate, compute_replay_past_tense_rate,
)


def _load_per_segment(frame_eval_dir: Path) -> dict[str, dict]:
    """Load per_segment.jsonl from a frame_description eval run, indexed by segment_id."""
    by_id: dict[str, dict] = {}
    for line in (frame_eval_dir / "per_segment.jsonl").read_text().splitlines():
        d = json.loads(line)
        by_id[d["segment_id"]] = d
    return by_id


def _load_segments(data_dir: Path) -> list[EvalSegment]:
    out = []
    for line in (data_dir / "eval_segments.jsonl").read_text().splitlines():
        d = json.loads(line)
        out.append(EvalSegment(
            half=d["half"], start_ms=d["start_ms"], end_ms=d["end_ms"],
            video_path=Path(d["video_path"]), category=d["category"],
        ))
    return out


def _seg_to_iso_ts(half: int, ms: int) -> str:
    """Synthesize a fake ISO timestamp for the segment (used by duration estimator)."""
    total_s = ms // 1000
    return f"2024-01-01T{(total_s // 3600) % 24:02d}:{(total_s // 60) % 60:02d}:{total_s % 60:02d}"


def _pick_primary_event(gt_events: set[str]) -> str:
    """Pick the most informative event for per_event_type bucketing.
    Priority: goal > substitution > foul > attack > kickoff > dead_ball; else 'empty'."""
    if not gt_events:
        return "empty"
    for cls in ("goal", "substitution", "foul", "attack", "kickoff", "dead_ball"):
        if cls in gt_events:
            return cls
    return next(iter(gt_events))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="commentary run name")
    p.add_argument("--frame-eval-name", required=True,
                   help="name of an existing frame_description eval run "
                        "(e.g. 'p3_balanced_imperative'); reads its per_segment.jsonl")
    p.add_argument("--resource-dir", default="../resource")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default="output")
    p.add_argument("--cache-dir", default=".cache")
    p.add_argument("--model", default=os.getenv("EVAL_COMMENTARY_MODEL", "qwen3.6-plus"))
    p.add_argument("--judge-model", default=os.getenv("EVAL_COMMENTARY_JUDGE_MODEL", "qwen3.6-plus"))
    p.add_argument("--limit", type=int, default=None, help="limit segments (debug)")
    p.add_argument("--prompt-file", default=None,
                   help="override commentary SYSTEM_PROMPT with file contents")
    p.add_argument("--no-short-circuit", action="store_true",
                   help="disable the code-level short-circuit for low-signal segments "
                        "(force LLM call on every segment, for ablation comparison)")
    args = p.parse_args()

    resource = Path(args.resource_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    frame_eval_dir = Path(args.output_dir).resolve() / args.frame_eval_name
    out_dir = Path(args.output_dir).resolve() / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(api_key=os.environ["BAILIAN_APIKEY"],
                    base_url=os.getenv("BAILIAN_BASE_URL",
                        "https://dashscope.aliyuncs.com/compatible-mode/v1"),
                    max_retries=5, timeout=120.0)
    commentary_cache = VLMCache(Path(args.cache_dir) / "commentary")
    judge_cache = VLMCache(Path(args.cache_dir) / "commentary_judge")

    bundle = load_all(resource)
    segments = _load_segments(data_dir)
    per_segment_frame_data = _load_per_segment(frame_eval_dir)
    if args.limit:
        segments = segments[:args.limit]

    cfg = CommentaryRunConfig(name=args.name, model=args.model)
    if args.prompt_file:
        cfg.system_prompt = Path(args.prompt_file).read_text()
        print(f"[run_commentary_eval] using prompt override from {args.prompt_file} "
              f"({len(cfg.system_prompt)} chars)")
    judge_items: list[dict] = []
    per_seg_dump: list[dict] = []
    cache_hits = 0
    cache_total = 0

    # Build a lookup of next-segment frame_descriptions for the lookahead-aware
    # prompt. Pairing is by adjacency in the eval_segments list within the same
    # half — N+1's frame_descriptions are passed as the "future context" hint
    # when generating commentary for N, matching the production
    # LookaheadBuffer's (current, next) pair semantics.
    def _next_fds(i: int) -> list | None:
        if i + 1 >= len(segments):
            return None
        nxt = segments[i + 1]
        if nxt.half != segments[i].half:
            return None
        return per_segment_frame_data.get(nxt.segment_id, {}).get("result") or None

    for i, seg in enumerate(segments):
        if seg.segment_id not in per_segment_frame_data:
            continue
        frame_descriptions = per_segment_frame_data[seg.segment_id]["result"]
        if not frame_descriptions:
            continue

        seg_start_ts = _seg_to_iso_ts(seg.half, seg.start_ms)
        seg_end_ts = _seg_to_iso_ts(seg.half, seg.end_ms)

        next_fds = _next_fds(i)

        # Recompute the recommended ROLE here so the cache key matches the
        # one the runner uses internally (the runner classifies again — same
        # input, same result).
        from eval.commentary.runner import commentary_cache_key
        from nv_demo.commentary.role_classifier import classify_recommended_role
        rec_role = classify_recommended_role(frame_descriptions, next_fds or [])
        key = commentary_cache_key(
            model=cfg.model, system_prompt=cfg.system_prompt,
            frame_descriptions=frame_descriptions,
            next_frame_descriptions=next_fds,
            recommended_role=rec_role,
        )
        was_cached = commentary_cache.get(key) is not None
        cache_total += 1
        if was_cached:
            cache_hits += 1

        result = generate_commentary(
            client=client, config=cfg,
            frame_descriptions=frame_descriptions,
            segment_start_ts=seg_start_ts, segment_end_ts=seg_end_ts,
            cache=commentary_cache,
            next_frame_descriptions=next_fds,
            short_circuit=not args.no_short_circuit,
        )
        commentary_text = result.commentary

        gt_events = events_in_segment(seg, bundle.v2)

        # Judge with cache key incorporating commentary text + frame hash
        import hashlib as _h
        fd_hash = _h.sha256(json.dumps(frame_descriptions, sort_keys=True,
                                        ensure_ascii=False).encode()).hexdigest()[:16]
        judge_key = judge_cache.key(
            model=args.judge_model, system_prompt="commentary_judge_v1",
            frames=[],
            additional_kwargs={
                "segment_id": seg.segment_id,
                "commentary": commentary_text,
                "fd_hash": fd_hash,
            },
        )
        cached_j = judge_cache.get(judge_key)
        if cached_j:
            judgment = cached_j[0]
        else:
            judgment = judge_commentary(
                client=client, judge_model=args.judge_model,
                commentary_text=commentary_text, frame_descriptions=frame_descriptions,
                gt_events=gt_events,
            )
            judge_cache.put(judge_key, [judgment])

        primary = _pick_primary_event(gt_events)
        judge_items.append({
            "primary_event": primary,
            "judgment": judgment,
            "gt_events": sorted(gt_events),
        })
        per_seg_dump.append({
            "segment_id": seg.segment_id,
            "category": seg.category,
            "gt_events": sorted(gt_events),
            "commentary": commentary_text,
            "role": result.role,
            "anchor_ms": result.anchor_ms,
            "recommended_role": rec_role,
            "parse_ok": result.parse_ok,
            "short_circuited": result.short_circuited,
            "has_lookahead": next_fds is not None,
            "judgment": judgment,
        })

    metrics = aggregate_commentary_judge_results(judge_items)
    silence_metrics = compute_silence_rate(per_seg_dump)
    replay_metrics = compute_replay_past_tense_rate(per_seg_dump, per_segment_frame_data)
    n_events = sum(1 for it in judge_items if it["primary_event"] != "empty")
    cache_hit_rate = cache_hits / cache_total if cache_total else 0.0

    md = render_commentary_report(
        run_name=args.name, commentary_model=args.model, judge_model=args.judge_model,
        frame_source=args.frame_eval_name, n_segments=len(judge_items),
        n_events=n_events, cache_hit_rate=cache_hit_rate, metrics=metrics,
        silence_metrics=silence_metrics, replay_metrics=replay_metrics,
    )
    (out_dir / "commentary_report.md").write_text(md)

    report_json = {
        "name": args.name, "frame_source": args.frame_eval_name,
        "commentary_model": args.model, "judge_model": args.judge_model,
        "n_segments": len(judge_items), "n_events": n_events,
        "cache_hit_rate": cache_hit_rate,
        "avg_factual_accuracy": metrics.avg_factual_accuracy,
        "avg_event_coverage": metrics.avg_event_coverage,
        "hallucination_rate": metrics.hallucination_rate,
        "per_class_event_recall": {
            k: {"tp": v.tp, "fn": v.fn, "recall": v.recall}
            for k, v in metrics.per_class_event_recall.items()
        },
        "failure_mode_counts": metrics.failure_mode_counts,
        "per_event_type": {
            k: {"avg_factual_accuracy": v.avg_factual_accuracy,
                "avg_event_coverage": v.avg_event_coverage,
                "hallucination_rate": v.hallucination_rate}
            for k, v in metrics.per_event_type.items()
        },
        "silence_metrics": {
            "silence_rate": silence_metrics.silence_rate,
            "n_target": silence_metrics.n_target,
            "n_silent": silence_metrics.n_silent,
            "avg_len_target": silence_metrics.avg_len_target,
        },
        "replay_metrics": {
            "past_tense_rate": replay_metrics.past_tense_rate,
            "n_target": replay_metrics.n_target,
            "n_past": replay_metrics.n_past,
        },
    }
    (out_dir / "commentary_report.json").write_text(
        json.dumps(report_json, ensure_ascii=False, indent=2))

    (out_dir / "commentary_per_segment.jsonl").write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in per_seg_dump))

    print(f"\n✓ Report written to {out_dir}")
    print(f"  factual avg:        {metrics.avg_factual_accuracy:.2f}/5")
    print(f"  event_coverage avg: {metrics.avg_event_coverage:.2f}/5")
    print(f"  hallucination:      {metrics.hallucination_rate:.1%}")
    print(f"  cache hit rate:     {cache_hit_rate:.0%}")


if __name__ == "__main__":
    main()
