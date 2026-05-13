from __future__ import annotations


def render_diff(baseline_name: str, new_name: str,
                *, baseline: dict[str, float], new: dict[str, float]) -> str:
    lines = [f"# Diff: {baseline_name} → {new_name}",
             "",
             "| metric | baseline | new | delta |",
             "|---|---|---|---|"]
    for key in sorted(set(baseline) | set(new)):
        b = baseline.get(key)
        n = new.get(key)
        if b is None or n is None:
            lines.append(f"| {key} | {b} | {n} | n/a |")
            continue
        delta = n - b
        if abs(delta) < 1e-9:
            marker = ""
            delta_str = f"{delta:+.2f}"
        elif delta > 0:
            marker = " ↑"
            delta_str = f"+{delta:.2f}"
        else:
            marker = " ↓"
            delta_str = f"{delta:.2f}"
        lines.append(f"| {key} | {b:.2f} | {n:.2f} | {delta_str}{marker} |")
    return "\n".join(lines)
