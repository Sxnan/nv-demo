from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from eval.data_loader import load_all
from eval.segment_builder import build_segments, sample_subset, build_score_timeline


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resource-dir", default="../resource")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--n-empty", type=int, default=50)
    p.add_argument("--n-replay", type=int, default=30)
    p.add_argument("--n-event", type=int, default=None,
                   help="cap event-segment count (default: include all). Set to "
                        "downsample event segments for prod-realistic distribution.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-name", default="eval_segments.jsonl",
                   help="output filename inside --data-dir")
    args = p.parse_args()

    resource_dir = Path(args.resource_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_all(resource_dir)
    print(f"Loaded: v2={len(bundle.v2)}, cameras={len(bundle.cameras)}, captions={len(bundle.captions)}")

    def _serialize(ev):
        d = asdict(ev)
        d["video_path"] = str(d["video_path"])
        return d

    with open(data_dir / "normalized_events.jsonl", "w") as f:
        for ev in bundle.v2 + bundle.cameras + bundle.captions:
            f.write(json.dumps(_serialize(ev), ensure_ascii=False) + "\n")

    segs = build_segments(video_dir=resource_dir)
    replay_only = [ev for ev in bundle.cameras if ev.mapped_scene_type == "replay"]
    subset = sample_subset(
        segs, v2_events=bundle.v2, replay_events=replay_only,
        n_empty=args.n_empty, n_replay=args.n_replay,
        n_event=args.n_event, seed=args.seed,
    )
    print(f"Sampled {len(subset)} eval segments (event/empty/replay)")
    with open(data_dir / args.out_name, "w") as f:
        for s in subset:
            d = asdict(s)
            d["video_path"] = str(d["video_path"])
            f.write(json.dumps(d) + "\n")

    timeline = build_score_timeline(bundle.v2)
    with open(data_dir / "score_timeline.json", "w") as f:
        json.dump({"points": timeline.points}, f)
    print(f"Score timeline: {len(timeline.points)} transitions")


if __name__ == "__main__":
    main()
