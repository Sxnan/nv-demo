from __future__ import annotations


def render_event_type_misses(misses: list[dict]) -> str:
    lines = ["# Event type misses (gt present, pred absent)"]
    for m in misses:
        lines.append(f"\n## {m['segment_id']} — missed: {', '.join(m['gt_only'])}")
        for f in m.get("frames", []):
            lines.append(f"- frame: {f.get('description', '')[:140]}")
    return "\n".join(lines)


def render_scene_type_confusion(confusion: dict[tuple[str, str], int]) -> str:
    lines = ["# scene_type confusion", "", "| gt → pred | count |", "|---|---|"]
    for (gt, pred), n in sorted(confusion.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {gt} → {pred} | {n} |")
    return "\n".join(lines)


def render_match_time_outliers(outliers: list[dict]) -> str:
    lines = ["# match_time outliers (offset > 30s)", "",
             "| segment | expected | pred | offset (s) |", "|---|---|---|---|"]
    for o in outliers:
        lines.append(f"| {o['segment_id']} | {o['expected']} | {o.get('pred')} | {o.get('offset_sec')} |")
    return "\n".join(lines)
