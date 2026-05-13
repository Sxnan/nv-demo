from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from eval.label_mapping import map_v2_event_type, map_camera_to_scene_type


@dataclass(frozen=True)
class LabeledEvent:
    half: int
    position_ms: int
    video_path: Path
    source: str
    raw_label: str
    mapped_event_type: Optional[str] = None
    mapped_scene_type: Optional[str] = None
    description_text: Optional[str] = None
    team: Optional[str] = None
    extra: dict = field(default_factory=dict)


@dataclass
class DataBundle:
    v2: list[LabeledEvent]
    cameras: list[LabeledEvent]
    captions: list[LabeledEvent]


def _parse_half(game_time: str) -> int:
    return int(game_time.split(" - ", 1)[0])


def _video_for_half(half: int, video_dir: Path) -> Path:
    return video_dir / f"{half}_720p.mp4"


def load_v2(path: Path, video_dir: Path) -> list[LabeledEvent]:
    data = json.loads(path.read_text())
    out: list[LabeledEvent] = []
    for a in data["annotations"]:
        half = _parse_half(a["gameTime"])
        if half > 2:
            continue
        out.append(LabeledEvent(
            half=half,
            position_ms=int(a.get("position", 0)),
            video_path=_video_for_half(half, video_dir),
            source="v2",
            raw_label=a["label"],
            mapped_event_type=map_v2_event_type(a["label"]),
            team=a.get("team"),
            extra={"visibility": a.get("visibility")},
        ))
    return out


def load_cameras(path: Path, video_dir: Path) -> list[LabeledEvent]:
    data = json.loads(path.read_text())
    out: list[LabeledEvent] = []
    for a in data["annotations"]:
        half = _parse_half(a["gameTime"])
        if half > 2:
            continue
        out.append(LabeledEvent(
            half=half,
            position_ms=int(a.get("position", 0)),
            video_path=_video_for_half(half, video_dir),
            source="cameras",
            raw_label=a["label"],
            mapped_scene_type=map_camera_to_scene_type(
                label=a["label"], replay=a.get("replay", ""),
                change_type=a.get("change_type", ""),
            ),
            extra={"replay": a.get("replay"), "change_type": a.get("change_type")},
        ))
    return out


def load_captions(path: Path, video_dir: Path) -> list[LabeledEvent]:
    data = json.loads(path.read_text())
    out: list[LabeledEvent] = []
    for a in data["annotations"]:
        half = _parse_half(a["gameTime"])
        if half > 2:
            continue
        out.append(LabeledEvent(
            half=half,
            position_ms=int(a.get("position", 0)),
            video_path=_video_for_half(half, video_dir),
            source="caption",
            raw_label=a.get("label") or "",
            description_text=a.get("description") or None,
            extra={"important": a.get("important")},
        ))
    return out


def load_all(resource_dir: Path) -> DataBundle:
    return DataBundle(
        v2=load_v2(resource_dir / "Labels-v2.json", resource_dir),
        cameras=load_cameras(resource_dir / "Labels-cameras.json", resource_dir),
        captions=load_captions(resource_dir / "Labels-caption.json", resource_dir),
    )
