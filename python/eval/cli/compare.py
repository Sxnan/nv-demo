from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.reporting.compare import render_diff


def _f1_from_counts(tp: int, fp: int, fn: int) -> float:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return (2 * p * r / (p + r)) if (p + r) else 0.0


def _load_summary(report_json: Path) -> dict[str, float]:
    data = json.loads(report_json.read_text())
    et = data["event_type"]["micro_avg"]
    return {
        "event_type_f1": _f1_from_counts(et["tp"], et["fp"], et["fn"]),
        "scene_accuracy": data["scene_type"]["accuracy"],
        "match_time_acc": data["match_time"]["accuracy_within_tol"],
        "score_acc": data["score"]["exact_accuracy"],
        "halluc_rate": data["description"]["hallucination_rate"],
        "factual": data["description"]["avg_factual_accuracy"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline")
    p.add_argument("new")
    p.add_argument("--output-dir", default="output")
    args = p.parse_args()

    out = Path(args.output_dir)
    baseline = _load_summary(out / args.baseline / "report.json")
    new = _load_summary(out / args.new / "report.json")
    print(render_diff(args.baseline, args.new, baseline=baseline, new=new))


if __name__ == "__main__":
    main()
