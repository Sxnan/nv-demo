"""Evaluate anchor_ms accuracy with two complementary metrics.

(1) **Frame-level (PRIMARY)** — `anchor_ms` vs the first event-bearing frame's
    `offset_ms` in N's own frame_descriptions (the actual VLM input the LLM
    sees). This measures whether the LLM correctly extracted the offset
    integer from its own context. **This is the metric you should trust** —
    the prompt asks the LLM to "copy the offset of the first event frame
    into ANCHOR_MS", and this metric directly checks that contract.

(2) **GT-based (DIAGNOSTIC)** — `anchor_ms` vs the nearest Labels-v2 GT
    event offset. Subject to methodology pitfalls:
      - Segment-boundary events labeled at offset=0 even when visible
        action is later or in N+1 (esp. 铺垫段 by design anchors near
        segment end → penalized 8+ seconds vs a boundary label)
      - Multi-event segments where GT-nearest event ≠ what commentary
        describes
      - Frame VLM event_type ≠ GT event_type (LLM works off frames)
    Use this only as a sanity check; substantial divergence between (1)
    and (2) usually points to methodology artifacts, not LLM failure.

Usage:
    python -m eval.cli.eval_anchor_accuracy <run_name> [--resource-dir ../resource]
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from eval.data_loader import load_all
from eval.segment_builder import EvalSegment


def _load_segments(data_dir: Path) -> list[EvalSegment]:
    out = []
    for line in (data_dir / "eval_segments.jsonl").read_text().splitlines():
        d = json.loads(line)
        out.append(EvalSegment(
            half=d["half"], start_ms=d["start_ms"], end_ms=d["end_ms"],
            video_path=Path(d["video_path"]), category=d["category"],
        ))
    return out


def _gt_event_offsets(seg: EvalSegment, v2_events, tolerance_ms: int = 1_000) -> list[tuple[int, str]]:
    """Return list of (offset_within_segment_ms, event_type) for GT events
    overlapping this segment. Offsets can be slightly negative (within tolerance)
    when an event lies just before segment.start_ms — we clamp to 0 for anchor
    comparison since negative offsets aren't a valid anchor."""
    lo = seg.start_ms - tolerance_ms
    hi = seg.end_ms + tolerance_ms
    out: list[tuple[int, str]] = []
    for ev in v2_events:
        if ev.half != seg.half or not ev.mapped_event_type:
            continue
        if lo <= ev.position_ms <= hi:
            offset = ev.position_ms - seg.start_ms
            # Clamp to segment range — anchor must be in [0, segment_duration]
            offset = max(0, min(offset, seg.end_ms - seg.start_ms))
            out.append((offset, ev.mapped_event_type))
    return out


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(pct * (len(s) - 1) / 100))))
    return s[k]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_name", help="commentary eval run name (subdir of output/)")
    p.add_argument("--resource-dir", default="../resource")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default="output")
    p.add_argument("--frame-eval-name", default=None,
                   help="name of frame_description eval run (e.g. p3_patched_v4); "
                        "required for the frame-level metric. Defaults to "
                        "'frame_source' field in the commentary report.")
    args = p.parse_args()

    resource = Path(args.resource_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.output_dir).resolve() / args.run_name

    bundle = load_all(resource)
    segments = _load_segments(data_dir)
    seg_by_id = {seg.segment_id: seg for seg in segments}

    per_seg = [json.loads(l) for l in (out_dir / "commentary_per_segment.jsonl").read_text().splitlines() if l.strip()]
    per_seg_by_id = {s["segment_id"]: s for s in per_seg}

    # Load frame_descriptions for the frame-level metric.
    frame_eval_name = args.frame_eval_name
    if frame_eval_name is None:
        try:
            rep = json.loads((out_dir / "commentary_report.json").read_text())
            frame_eval_name = rep.get("frame_source")
        except Exception:
            frame_eval_name = None
    fds_by_seg: dict[str, list[dict]] = {}
    if frame_eval_name:
        fe_path = Path(args.output_dir).resolve() / frame_eval_name / "per_segment.jsonl"
        if fe_path.exists():
            for line in fe_path.read_text().splitlines():
                d = json.loads(line)
                fds_by_seg[d["segment_id"]] = d.get("result") or []

    # Per-segment anchor errors
    rows: list[dict] = []
    for sid, ps in per_seg_by_id.items():
        if ps.get("short_circuited"):
            continue
        seg = seg_by_id.get(sid)
        if seg is None:
            continue
        gt_offsets = _gt_event_offsets(seg, bundle.v2)
        if not gt_offsets:
            continue  # no GT event → anchor accuracy not measurable
        anchor_ms = int(ps.get("anchor_ms") or 0)
        # Nearest GT event offset; the LLM tries to align speech to the most
        # salient event, so "nearest" is the right comparison even when the
        # segment has multiple GT events.
        nearest_offset, nearest_event = min(
            gt_offsets, key=lambda x: abs(anchor_ms - x[0])
        )
        err = abs(anchor_ms - nearest_offset)
        rows.append({
            "segment_id": sid,
            "role": ps.get("role"),
            "anchor_ms": anchor_ms,
            "nearest_gt_offset_ms": nearest_offset,
            "nearest_gt_event": nearest_event,
            "error_ms": err,
            "all_gt_offsets": [(o, e) for o, e in gt_offsets],
            "category": ps.get("category"),
        })

    # ── Frame-level metric (PRIMARY) ────────────────────────────────────
    # Compares anchor_ms to the first event-bearing frame's offset_ms in N's
    # own VLM output — i.e. exactly what the prompt instructs the LLM to do.
    frame_rows: list[dict] = []
    for sid, ps in per_seg_by_id.items():
        if ps.get("short_circuited"):
            continue
        fds = fds_by_seg.get(sid, [])
        ev_offsets = [fd.get("offset_ms", 0) for fd in fds if fd.get("event_type")]
        if not ev_offsets:
            continue
        anchor_ms = int(ps.get("anchor_ms") or 0)
        first_event_offset = min(ev_offsets)
        frame_rows.append({
            "segment_id": sid,
            "role": ps.get("role"),
            "anchor_ms": anchor_ms,
            "first_event_offset_ms": first_event_offset,
            "error_ms": abs(anchor_ms - first_event_offset),
        })

    if not rows and not frame_rows:
        print("No segments with both anchor_ms and event signal found.")
        return

    print(f"\n=== Anchor accuracy: {args.run_name} ===\n")

    # PRIMARY metric
    if frame_rows:
        fe = [r["error_ms"] for r in frame_rows]
        print(f"## PRIMARY: |anchor_ms − first event-bearing frame's offset_ms in N|")
        print(f"   (what the prompt asks the LLM to do — copy the first-event offset)")
        print(f"   measurable: {len(fe)} segments")
        print(f"   mean:   {statistics.mean(fe):.0f} ms")
        print(f"   median: {statistics.median(fe):.0f} ms")
        print(f"   p90:    {_percentile(fe, 90):.0f} ms")
        for tol_s, label in ((0.5, "500ms"), (1, "1s"), (2, "2s")):
            within = sum(1 for e in fe if e <= tol_s * 1000)
            print(f"   within ±{label}: {within}/{len(fe)} ({within / len(fe):.1%})")
        # Per-ROLE breakdown
        by_role: dict[str, list[int]] = defaultdict(list)
        for r in frame_rows:
            by_role[r["role"] or "?"].append(r["error_ms"])
        print(f"   per-ROLE:")
        for role, role_errs in sorted(by_role.items(), key=lambda x: -len(x[1])):
            if role_errs:
                wi = sum(1 for e in role_errs if e <= 1000) / len(role_errs)
                print(f"     {role:8s}: mean={statistics.mean(role_errs):5.0f}ms median={statistics.median(role_errs):5.0f}ms ±1s={wi:.0%} n={len(role_errs)}")
        print()

    if not rows:
        print("(Skipping GT-based diagnostic — no segments with overlapping Labels-v2 events)")
        return

    # DIAGNOSTIC metric (GT-based)
    errs = [r["error_ms"] for r in rows]
    print(f"## DIAGNOSTIC: |anchor_ms − nearest_GT_event_offset|")
    print(f"   (CAVEAT: GT events may be point-labeled at segment boundaries / "
          f"different timestamps than visible action; 铺垫段 by design anchors near "
          f"segment end and gets penalized when GT event is at offset 0; use the "
          f"primary metric above for actual LLM behavior assessment)")
    print(f"   measurable: {len(rows)} segments (of {len(per_seg)} total, "
          f"{sum(1 for s in per_seg if s.get('short_circuited'))} short-circuited, "
          f"{len(per_seg) - len(rows) - sum(1 for s in per_seg if s.get('short_circuited'))} have no GT event)")
    print()
    print(f"   |anchor_ms − nearest_GT_event_offset|:")
    print(f"  mean:   {statistics.mean(errs):.0f} ms")
    print(f"  median: {statistics.median(errs):.0f} ms")
    print(f"  p90:    {_percentile(errs, 90):.0f} ms")
    print(f"  p95:    {_percentile(errs, 95):.0f} ms")
    print(f"  max:    {max(errs)} ms")
    print()
    for tol_s in (1, 2, 3, 5):
        tol_ms = tol_s * 1000
        within = sum(1 for e in errs if e <= tol_ms)
        print(f"  within ±{tol_s}s: {within}/{len(errs)} ({within / len(errs):.1%})")
    print()

    # Naive baselines for comparison
    # Each segment's "naive anchor=0" error == nearest_gt_offset
    naive0_errs = [r["nearest_gt_offset_ms"] for r in rows]
    # Naive "segment midpoint" anchor
    midpoint_errs = []
    for r in rows:
        seg = seg_by_id[r["segment_id"]]
        seg_dur = seg.end_ms - seg.start_ms
        midpoint = seg_dur // 2
        nearest = min((o for o, _ in r["all_gt_offsets"]), key=lambda o: abs(midpoint - o))
        midpoint_errs.append(abs(midpoint - nearest))
    print("Naive-baseline comparison (lower is better):")
    print(f"  anchor=0 mean error:        {statistics.mean(naive0_errs):.0f} ms")
    print(f"  segment-midpoint mean err:  {statistics.mean(midpoint_errs):.0f} ms")
    print(f"  LLM-emitted mean error:     {statistics.mean(errs):.0f} ms")
    print(f"  → LLM beats anchor=0 by:    {statistics.mean(naive0_errs) - statistics.mean(errs):+.0f} ms")
    print(f"  → LLM beats midpoint by:    {statistics.mean(midpoint_errs) - statistics.mean(errs):+.0f} ms")
    print()

    # Per-ROLE breakdown
    by_role: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        by_role[r["role"] or "?"].append(r["error_ms"])
    print("Per-ROLE error (mean / median / count):")
    for role, role_errs in sorted(by_role.items(), key=lambda x: -len(x[1])):
        if not role_errs:
            continue
        print(f"  {role:8s}: mean={statistics.mean(role_errs):5.0f}ms  "
              f"median={statistics.median(role_errs):5.0f}ms  "
              f"n={len(role_errs)}")
    print()

    # Per-event-type breakdown (which event types are easier to anchor?)
    by_event: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        by_event[r["nearest_gt_event"]].append(r["error_ms"])
    print("Per nearest-GT-event-type (mean / count):")
    for ev, ev_errs in sorted(by_event.items(), key=lambda x: -len(x[1])):
        print(f"  {ev:14s}: mean={statistics.mean(ev_errs):5.0f}ms  n={len(ev_errs)}")
    print()

    # Worst offenders
    rows.sort(key=lambda r: -r["error_ms"])
    print("Worst-aligned segments (top 8):")
    for r in rows[:8]:
        print(f"  [{r['segment_id']}] anchor={r['anchor_ms']}ms, "
              f"nearest_gt({r['nearest_gt_event']})={r['nearest_gt_offset_ms']}ms, "
              f"err={r['error_ms']}ms, role={r['role']}")

    # Write JSON dump for downstream analysis
    fe_summary = None
    if frame_rows:
        fe = [r["error_ms"] for r in frame_rows]
        fe_summary = {
            "n_measurable": len(fe),
            "mean_err_ms": round(statistics.mean(fe), 1),
            "median_err_ms": round(statistics.median(fe), 1),
            "p90_err_ms": round(_percentile(fe, 90), 1),
            "within_500ms": sum(1 for e in fe if e <= 500) / len(fe),
            "within_1s": sum(1 for e in fe if e <= 1000) / len(fe),
            "within_2s": sum(1 for e in fe if e <= 2000) / len(fe),
        }
    summary = {
        "run_name": args.run_name,
        "frame_level": fe_summary,
        "gt_based": {
            "n_measurable": len(rows),
            "mean_err_ms": round(statistics.mean(errs), 1),
            "median_err_ms": round(statistics.median(errs), 1),
            "p90_err_ms": round(_percentile(errs, 90), 1),
            "p95_err_ms": round(_percentile(errs, 95), 1),
            "max_err_ms": max(errs),
            "within_1s": sum(1 for e in errs if e <= 1000) / len(errs),
            "within_2s": sum(1 for e in errs if e <= 2000) / len(errs),
            "within_3s": sum(1 for e in errs if e <= 3000) / len(errs),
            "naive_zero_mean_err_ms": round(statistics.mean(naive0_errs), 1),
            "midpoint_mean_err_ms": round(statistics.mean(midpoint_errs), 1),
            "per_role": {
                role: {
                    "mean_err_ms": round(statistics.mean(role_errs), 1),
                    "median_err_ms": round(statistics.median(role_errs), 1),
                    "n": len(role_errs),
                } for role, role_errs in by_role.items() if role_errs
            },
            "per_event": {
                ev: {"mean_err_ms": round(statistics.mean(ev_errs), 1), "n": len(ev_errs)}
                for ev, ev_errs in by_event.items()
            },
        },
    }
    (out_dir / "anchor_accuracy.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(f"\n✓ Summary written to {out_dir / 'anchor_accuracy.json'}")


if __name__ == "__main__":
    main()
