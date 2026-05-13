"""Offline simulation: apply commentary verifier to an existing commentary
eval run and compute the projected hallucination rate post-verifier.

For each segment in the commentary run:
  - read the commentary_text + frame_descriptions
  - call verify_commentary with the production verifier model
  - mark the segment as suppressed if verifier flags fabrication

Then recompute the headline metrics (hallucination_rate, silence_rate) as
if the verifier were live: suppressed segments count as silent (commentary
== "") and therefore not a hallucination.

Usage:
  python eval/cli/simulate_verifier.py \\
      --frame-eval p3_prodlike --commentary-eval commentary_prodlike \\
      --output commentary_prodlike_verified
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Stub pyflink so we can import commentary_verifier without flink runtime
if "pyflink.dataframe" not in sys.modules:
    pf = types.ModuleType("pyflink.dataframe")
    pf.udf = lambda **kw: (lambda f: f)
    pf.DataType = type("DT", (), {
        "binary": staticmethod(lambda: None), "string": staticmethod(lambda: None),
    })
    pf.DataFrame = type("DF", (), {})
    pf.col = lambda n: n
    pf.from_table = lambda *a, **k: None
    sys.modules["pyflink.dataframe"] = pf

from openai import OpenAI  # noqa: E402

from nv_demo.commentary.commentary_verifier import should_emit_commentary  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frame-eval", required=True)
    p.add_argument("--commentary-eval", required=True)
    p.add_argument("--output", required=True, help="output dir name (created)")
    p.add_argument("--output-dir", default="output")
    p.add_argument("--verifier-model", default=os.getenv("EVAL_VERIFIER_MODEL", "qwen3.6-plus"))
    p.add_argument("--parallelism", type=int, default=8)
    args = p.parse_args()

    base = Path(args.output_dir).resolve()
    frame_path = base / args.frame_eval / "per_segment.jsonl"
    comm_path = base / args.commentary_eval / "commentary_per_segment.jsonl"
    out_dir = base / args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = {d["segment_id"]: d for d in
              (json.loads(l) for l in frame_path.read_text().splitlines())}
    comm_segs = [json.loads(l) for l in comm_path.read_text().splitlines()]

    client = OpenAI(
        api_key=os.environ["BAILIAN_APIKEY"],
        base_url=os.getenv("BAILIAN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        max_retries=3, timeout=60.0,
    )

    def verify_one(d):
        sid = d["segment_id"]
        commentary = d.get("commentary", "") or ""
        if len(commentary.strip()) <= 12:
            return sid, True, [], commentary
        fd = frames.get(sid, {}).get("result", [])
        should_emit, residual = should_emit_commentary(
            client=client, model=args.verifier_model,
            commentary=commentary, frame_descriptions=fd,
        )
        return sid, should_emit, residual, commentary

    print(f"[verifier-sim] {len(comm_segs)} segs, {sum(1 for d in comm_segs if len(d.get('commentary','')) > 12)} non-silent need verification")
    print(f"[verifier-sim] verifier_model={args.verifier_model} parallelism={args.parallelism}")

    t0 = time.time()
    results: dict = {}
    with ThreadPoolExecutor(max_workers=args.parallelism) as ex:
        futures = {ex.submit(verify_one, d): d["segment_id"] for d in comm_segs}
        for i, fut in enumerate(as_completed(futures), 1):
            sid, grounded, fabs, original = fut.result()
            results[sid] = (grounded, fabs, original)
            if i % 25 == 0:
                print(f"[verifier-sim] {i}/{len(futures)} done, {time.time()-t0:.0f}s elapsed")

    # Build final output: replace commentary with "" when not grounded
    out_lines = []
    suppressed = 0
    suppressed_was_halu = 0
    halu_remaining = 0
    for d in comm_segs:
        sid = d["segment_id"]
        grounded, fabs, original = results.get(sid, (True, [], d.get("commentary", "")))
        was_halu = bool(d.get("judgment", {}).get("hallucination"))
        new = dict(d)
        new["original_commentary"] = original
        new["verifier_grounded"] = grounded
        new["verifier_fabrications"] = fabs
        if not grounded:
            new["commentary"] = ""
            suppressed += 1
            if was_halu:
                suppressed_was_halu += 1
        else:
            if was_halu:
                halu_remaining += 1
        out_lines.append(json.dumps(new, ensure_ascii=False))

    (out_dir / "verified_per_segment.jsonl").write_text("\n".join(out_lines))

    print()
    print(f"=== Verifier simulation result ===")
    print(f"  total segments:                {len(comm_segs)}")
    print(f"  verifier suppressed:           {suppressed}")
    print(f"    of which were hallucinations: {suppressed_was_halu}")
    print(f"    of which were false positive: {suppressed - suppressed_was_halu}")
    print(f"  remaining hallucinations:      {halu_remaining}")
    halu_before = suppressed_was_halu + halu_remaining
    halu_after = halu_remaining
    print(f"  halu rate before: {halu_before}/{len(comm_segs)} = {100*halu_before/len(comm_segs):.1f}%")
    print(f"  halu rate after:  {halu_after}/{len(comm_segs)} = {100*halu_after/len(comm_segs):.1f}%")
    if halu_before:
        print(f"  recall (caught/total halu): {suppressed_was_halu}/{halu_before} = {100*suppressed_was_halu/halu_before:.0f}%")
    if suppressed:
        precision = suppressed_was_halu / suppressed
        print(f"  precision (caught/suppressed): {suppressed_was_halu}/{suppressed} = {100*precision:.0f}%")

    print(f"\n[verifier-sim] elapsed: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
