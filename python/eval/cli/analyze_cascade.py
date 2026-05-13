"""Compute two-stage recall: frame_desc recall on GT events,
commentary recall on frame_desc-tagged events. Helps locate where
event coverage drops happen in the cascade.

Usage:
  python eval/cli/analyze_cascade.py --frame-eval p4_recall_focused \\
      --commentary-eval commentary_sc_p4
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frame-eval", required=True)
    p.add_argument("--commentary-eval", required=True)
    p.add_argument("--output-dir", default="output")
    args = p.parse_args()

    out = Path(args.output_dir).resolve()
    frame = {d["segment_id"]: d for d in
             (json.loads(l) for l in (out / args.frame_eval / "per_segment.jsonl").read_text().splitlines())}
    comm = [json.loads(l) for l in
            (out / args.commentary_eval / "commentary_per_segment.jsonl").read_text().splitlines()]

    stage_a = defaultdict(lambda: {"tot": 0, "caught": 0})
    stage_b = defaultdict(lambda: {"tot": 0, "mentioned": 0})

    for d in comm:
        sid = d["segment_id"]
        gt = set(d.get("gt_events") or [])
        judgment = d.get("judgment", {})
        if not judgment:
            continue
        mentioned = set(judgment.get("events_mentioned") or [])
        fd = frame.get(sid, {}).get("result", [])
        frame_events = set()
        for f in fd:
            if f.get("event_type"):
                frame_events.update(f["event_type"])
        for cls in gt:
            stage_a[cls]["tot"] += 1
            if cls in frame_events:
                stage_a[cls]["caught"] += 1
        for cls in frame_events & gt:
            stage_b[cls]["tot"] += 1
            if cls in mentioned:
                stage_b[cls]["mentioned"] += 1

    print(f"=== Cascade analysis: {args.frame_eval} + {args.commentary_eval} ===\n")
    print(f"{'class':<14}{'gt_tot':>8}{'frame_caught':>14}{'frame_recall':>14}"
          f"{'comm_ment':>12}{'comm_recall':>14}{'e2e_recall':>14}")
    overall = {"tot": 0, "caught": 0, "mentioned": 0}
    for cls in sorted(stage_a.keys(), key=lambda c: -stage_a[c]["tot"]):
        a = stage_a[cls]
        b = stage_b[cls]
        f_rec = a["caught"] / a["tot"] if a["tot"] else 0
        c_rec = b["mentioned"] / b["tot"] if b["tot"] else 0
        e2e = b["mentioned"] / a["tot"] if a["tot"] else 0
        print(f"{cls:<14}{a['tot']:>8}{a['caught']:>14}{f_rec:>13.0%}"
              f"{b['mentioned']:>12}{c_rec:>13.0%}{e2e:>13.0%}")
        overall["tot"] += a["tot"]
        overall["caught"] += a["caught"]
        overall["mentioned"] += b["mentioned"]
    print("-" * 88)
    f_rec = overall["caught"] / overall["tot"] if overall["tot"] else 0
    e2e = overall["mentioned"] / overall["tot"] if overall["tot"] else 0
    print(f"{'OVERALL':<14}{overall['tot']:>8}{overall['caught']:>14}{f_rec:>13.0%}"
          f"{overall['mentioned']:>12}{'':>13}{e2e:>13.0%}")


if __name__ == "__main__":
    main()
