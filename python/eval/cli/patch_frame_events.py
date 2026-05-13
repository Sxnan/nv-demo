"""Eval-only wrapper: re-process an existing frame_desc per_segment.jsonl
through the production event_type_patcher and write a new directory.

Used in eval to test the patcher's effect on existing frame_desc outputs
without re-running the VLM. Production code applies the same logic
inline in nv_demo/commentary/frame_description_udf.py.

Usage:
  python eval/cli/patch_frame_events.py --input p3_balanced_imperative \\
      --output p3_patched
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from collections import defaultdict
from pathlib import Path

# Stub pyflink so nv_demo.commentary.__init__ can be imported in pure-python eval.
if "pyflink.dataframe" not in sys.modules:
    pf = types.ModuleType("pyflink.dataframe")
    pf.udf = lambda **kw: (lambda f: f)
    pf.DataType = type("DataType", (), {
        "binary": staticmethod(lambda: None),
        "string": staticmethod(lambda: None),
    })
    pf.DataFrame = type("DataFrame", (), {})
    pf.col = lambda name: name
    pf.from_table = lambda *a, **kw: None
    sys.modules["pyflink.dataframe"] = pf

from nv_demo.commentary.event_type_patcher import (  # noqa: E402
    patch_event_types, patch_segment_event_types,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True,
                   help="frame_desc eval run name (under --output-dir)")
    p.add_argument("--output", required=True,
                   help="patched run name (will be created)")
    p.add_argument("--output-dir", default="output")
    args = p.parse_args()

    base = Path(args.output_dir).resolve()
    in_dir = base / args.input
    out_dir = base / args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    in_lines = (in_dir / "per_segment.jsonl").read_text().splitlines()
    out_lines: list[str] = []
    add_counts: dict[str, int] = defaultdict(int)
    n_frames_touched = 0

    for line in in_lines:
        seg = json.loads(line)
        # Stage 1: per-frame keyword patching
        per_frame = []
        for f in seg.get("result", []):
            per_frame.append(patch_event_types(f))
        # Stage 2: cross-frame smoothing
        smoothed = patch_segment_event_types(per_frame)

        # Bookkeeping: count newly-added tags vs the ORIGINAL input
        for orig, final in zip(seg.get("result", []), smoothed):
            orig_ev = set(orig.get("event_type") or [])
            final_ev = set(final.get("event_type") or [])
            added = final_ev - orig_ev
            if added:
                n_frames_touched += 1
                for cls in added:
                    add_counts[cls] += 1

        all_events = set()
        for f in smoothed:
            if f.get("event_type"):
                all_events.update(f["event_type"])
        new_seg = dict(seg)
        new_seg["result"] = smoothed
        new_seg["pred_events"] = sorted(all_events)
        out_lines.append(json.dumps(new_seg, ensure_ascii=False))

    (out_dir / "per_segment.jsonl").write_text("\n".join(out_lines))

    print(f"Patched {n_frames_touched} frames across {len(in_lines)} segments")
    print(f"Added event_type tags:")
    for cls, cnt in sorted(add_counts.items(), key=lambda x: -x[1]):
        print(f"  +{cls}: {cnt}")
    print(f"\nOutput: {out_dir / 'per_segment.jsonl'}")


if __name__ == "__main__":
    main()
