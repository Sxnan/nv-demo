from __future__ import annotations

CURRENT_EVENT_TYPES = frozenset({
    "goal", "attack", "foul", "dead_ball", "substitution", "kickoff", "halftime",
})

CURRENT_SCENE_TYPES = frozenset({"live", "replay", "celebration", "stats_overlay"})

_V2_TO_EVENT_TYPE: dict[str, str] = {
    "Goal": "goal",
    "Penalty": "dead_ball",
    "Shots on target": "attack",
    "Shots off target": "attack",
    "Foul": "foul",
    "Yellow card": "foul",
    "Yellow->red card": "foul",
    "Substitution": "substitution",
    "Kick-off": "kickoff",
    "Throw-in": "dead_ball",
    "Corner": "dead_ball",
    "Direct free-kick": "dead_ball",
    "Indirect free-kick": "dead_ball",
    "Clearance": "dead_ball",
    "Ball out of play": "dead_ball",
    "Offside": "dead_ball",
}

V2_EVENT_LABELS = frozenset(_V2_TO_EVENT_TYPE.keys())


def map_v2_event_type(label: str) -> str | None:
    return _V2_TO_EVENT_TYPE.get(label)


def map_camera_to_scene_type(*, label: str, replay: str, change_type: str) -> str:
    if replay == "replay":
        return "replay"
    if change_type == "logo":
        return "stats_overlay"
    return "live"
