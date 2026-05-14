"""Compare two commentary eval runs and print a delta report.

Usage:
    python -m eval.cli.diff_commentary_runs <baseline_run> <new_run>

Reads `commentary_report.json` and `commentary_per_segment.jsonl` from each
run directory and prints metrics deltas + per-ROLE breakdown (if new run
has role labels) + sample diffs of segments that flipped factually.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _load_report(run_dir: Path) -> dict:
    return json.loads((run_dir / "commentary_report.json").read_text())


def _load_segments(run_dir: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (run_dir / "commentary_per_segment.jsonl").read_text().splitlines()
        if line.strip()
    ]


def _summarize_metrics(report: dict) -> str:
    return (
        f"  factual_avg:        {report['avg_factual_accuracy']:.3f}/5\n"
        f"  event_coverage:     {report['avg_event_coverage']:.3f}/5\n"
        f"  hallucination_rate: {report['hallucination_rate']:.1%}\n"
        f"  silence_rate:       {report['silence_metrics']['silence_rate']:.1%}\n"
        f"  replay_past_tense:  {report['replay_metrics']['past_tense_rate']:.1%}\n"
        f"  n_segments:         {report['n_segments']}\n"
        f"  n_events:           {report['n_events']}\n"
    )


def _delta(a: float, b: float, fmt: str = "{:+.3f}") -> str:
    return fmt.format(b - a)


def _delta_pct(a: float, b: float) -> str:
    return f"{(b - a) * 100:+.2f} pp"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline_run")
    p.add_argument("new_run")
    p.add_argument("--output-dir", default="output")
    p.add_argument("--samples", type=int, default=5)
    args = p.parse_args()

    out = Path(args.output_dir).resolve()
    baseline_dir = out / args.baseline_run
    new_dir = out / args.new_run

    b_report = _load_report(baseline_dir)
    n_report = _load_report(new_dir)
    b_segs = _load_segments(baseline_dir)
    n_segs = _load_segments(new_dir)

    b_by_id = {s["segment_id"]: s for s in b_segs}
    n_by_id = {s["segment_id"]: s for s in n_segs}

    print(f"\n=== Commentary Eval Diff ===")
    print(f"Baseline: {args.baseline_run}")
    print(f"New:      {args.new_run}\n")
    print("BASELINE:")
    print(_summarize_metrics(b_report))
    print("NEW:")
    print(_summarize_metrics(n_report))

    print("DELTA:")
    print(f"  factual_avg:        {_delta(b_report['avg_factual_accuracy'], n_report['avg_factual_accuracy'])}")
    print(f"  event_coverage:     {_delta(b_report['avg_event_coverage'], n_report['avg_event_coverage'])}")
    print(f"  hallucination_rate: {_delta_pct(b_report['hallucination_rate'], n_report['hallucination_rate'])}")
    print(f"  silence_rate:       {_delta_pct(b_report['silence_metrics']['silence_rate'], n_report['silence_metrics']['silence_rate'])}")
    print(f"  replay_past_tense:  {_delta_pct(b_report['replay_metrics']['past_tense_rate'], n_report['replay_metrics']['past_tense_rate'])}")
    print()

    # Per-event-recall delta
    print("PER-CLASS EVENT RECALL DELTA:")
    b_recall = b_report["per_class_event_recall"]
    n_recall = n_report["per_class_event_recall"]
    for cls in sorted(set(b_recall) | set(n_recall)):
        b_r = b_recall.get(cls, {}).get("recall", 0.0)
        n_r = n_recall.get(cls, {}).get("recall", 0.0)
        b_tp = b_recall.get(cls, {}).get("tp", 0)
        n_tp = n_recall.get(cls, {}).get("tp", 0)
        delta = (n_r - b_r) * 100
        print(f"  {cls:14s}: {b_r:.2%} → {n_r:.2%}  ({delta:+.1f} pp, tp {b_tp}→{n_tp})")
    print()

    # Failure mode comparison
    print("FAILURE MODE COUNTS:")
    b_fm = Counter(b_report.get("failure_mode_counts", {}))
    n_fm = Counter(n_report.get("failure_mode_counts", {}))
    for mode in sorted(set(b_fm) | set(n_fm)):
        print(f"  {mode:32s}: {b_fm.get(mode, 0):4d} → {n_fm.get(mode, 0):4d}")
    print()

    # ROLE distribution in NEW run (if available)
    if n_segs and "role" in n_segs[0]:
        role_counter = Counter(s.get("role", "?") for s in n_segs)
        rec_role_counter = Counter(s.get("recommended_role", "?") for s in n_segs)
        print("ROLE DISTRIBUTION (new run):")
        for r in sorted(role_counter):
            print(f"  {r:8s}: emitted={role_counter[r]:4d}, recommended={rec_role_counter.get(r, 0):4d}")
        # Override rate
        override = sum(1 for s in n_segs if s.get("role") != s.get("recommended_role"))
        print(f"  LLM overrode recommendation: {override}/{len(n_segs)} ({override / len(n_segs):.1%})")
        print()

    # Lookahead presence
    if n_segs and "has_lookahead" in n_segs[0]:
        with_la = sum(1 for s in n_segs if s.get("has_lookahead"))
        print(f"LOOKAHEAD COVERAGE: {with_la}/{len(n_segs)} segments had a next-segment context ({with_la / len(n_segs):.1%})")
        print()

    # Anchor distribution
    if n_segs and "anchor_ms" in n_segs[0]:
        anchors = [s.get("anchor_ms", 0) for s in n_segs if not s.get("short_circuited")]
        nonzero = sum(1 for a in anchors if a > 0)
        if anchors:
            print(f"ANCHOR_MS DISTRIBUTION (non-short-circuit): {len(anchors)} segments")
            print(f"  zero anchor_ms:   {len(anchors) - nonzero} ({(len(anchors) - nonzero) / len(anchors):.1%})")
            print(f"  non-zero:         {nonzero} ({nonzero / len(anchors):.1%})")
            if nonzero:
                nz = [a for a in anchors if a > 0]
                print(f"  non-zero range:   {min(nz)}–{max(nz)}ms, median={sorted(nz)[len(nz)//2]}ms")
        print()

    # Parse failure rate
    if n_segs and "parse_ok" in n_segs[0]:
        parse_failures = sum(1 for s in n_segs if not s.get("parse_ok") and not s.get("short_circuited"))
        print(f"STRUCTURED OUTPUT PARSE FAILURES: {parse_failures}/{len(n_segs)} ({parse_failures / max(1, len(n_segs)):.1%})")
        print()

    # Find segments that became factually worse in new run vs baseline
    worse_examples = []
    for sid, n_seg in n_by_id.items():
        if sid not in b_by_id:
            continue
        b_seg = b_by_id[sid]
        b_fa = b_seg["judgment"].get("factual_accuracy", 5)
        n_fa = n_seg["judgment"].get("factual_accuracy", 5)
        if b_fa is None or n_fa is None:
            continue
        if n_fa < b_fa - 1:
            worse_examples.append((b_fa - n_fa, sid, b_seg, n_seg))

    worse_examples.sort(reverse=True)
    if worse_examples:
        print(f"SEGMENTS THAT REGRESSED (factual ≥1 drop): {len(worse_examples)}")
        for drop, sid, b_seg, n_seg in worse_examples[:args.samples]:
            print(f"  [{sid}] factual {b_seg['judgment']['factual_accuracy']} → {n_seg['judgment']['factual_accuracy']} (drop {drop})")
            print(f"    gt_events: {b_seg['gt_events']}")
            print(f"    BASELINE: {b_seg['commentary'][:120]!r}")
            print(f"    NEW:      {n_seg['commentary'][:120]!r}")
            if n_seg.get("role"):
                print(f"    role={n_seg.get('role')}, rec={n_seg.get('recommended_role')}, anchor_ms={n_seg.get('anchor_ms')}")
            print(f"    NEW failures: {n_seg['judgment'].get('failure_modes', [])}")
            print()

    # Find segments that became factually better
    better_examples = []
    for sid, n_seg in n_by_id.items():
        if sid not in b_by_id:
            continue
        b_seg = b_by_id[sid]
        b_fa = b_seg["judgment"].get("factual_accuracy", 5)
        n_fa = n_seg["judgment"].get("factual_accuracy", 5)
        if b_fa is None or n_fa is None:
            continue
        if n_fa > b_fa + 1:
            better_examples.append((n_fa - b_fa, sid, b_seg, n_seg))

    better_examples.sort(reverse=True)
    if better_examples:
        print(f"SEGMENTS THAT IMPROVED (factual ≥1 gain): {len(better_examples)}")
        for gain, sid, b_seg, n_seg in better_examples[:args.samples]:
            print(f"  [{sid}] factual {b_seg['judgment']['factual_accuracy']} → {n_seg['judgment']['factual_accuracy']} (gain {gain})")
            print(f"    gt_events: {b_seg['gt_events']}")
            print(f"    BASELINE: {b_seg['commentary'][:120]!r}")
            print(f"    NEW:      {n_seg['commentary'][:120]!r}")
            print()


if __name__ == "__main__":
    main()
