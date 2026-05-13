from eval.label_mapping import (
    map_v2_event_type, map_camera_to_scene_type, V2_EVENT_LABELS, CURRENT_EVENT_TYPES,
)


def test_v2_event_type_known_labels():
    assert map_v2_event_type("Goal") == "goal"
    assert map_v2_event_type("Penalty") == "dead_ball"
    assert map_v2_event_type("Shots on target") == "attack"
    assert map_v2_event_type("Shots off target") == "attack"
    assert map_v2_event_type("Foul") == "foul"
    assert map_v2_event_type("Yellow card") == "foul"
    assert map_v2_event_type("Yellow->red card") == "foul"
    assert map_v2_event_type("Substitution") == "substitution"
    assert map_v2_event_type("Kick-off") == "kickoff"
    for dead in ["Throw-in", "Corner", "Direct free-kick", "Indirect free-kick",
                 "Clearance", "Ball out of play", "Offside"]:
        assert map_v2_event_type(dead) == "dead_ball", dead


def test_v2_event_type_unknown_returns_none():
    assert map_v2_event_type("Unknown thing") is None


def test_all_v2_labels_have_mapping():
    for label in V2_EVENT_LABELS:
        assert map_v2_event_type(label) is not None, label
        assert map_v2_event_type(label) in CURRENT_EVENT_TYPES


def test_camera_replay_dominates():
    assert map_camera_to_scene_type(label="Main camera center", replay="replay",
                                    change_type="abrupt") == "replay"
    assert map_camera_to_scene_type(label="Close-up player or field referee", replay="replay",
                                    change_type="smooth") == "replay"


def test_camera_logo_change_is_stats_overlay():
    assert map_camera_to_scene_type(label="Public", replay="replay",
                                    change_type="logo") == "replay"  # replay wins over logo
    assert map_camera_to_scene_type(label="Main camera center", replay="real-time",
                                    change_type="logo") == "stats_overlay"


def test_camera_realtime_default_live():
    assert map_camera_to_scene_type(label="Main camera center", replay="real-time",
                                    change_type="abrupt") == "live"
    assert map_camera_to_scene_type(label="Close-up player or field referee", replay="real-time",
                                    change_type="smooth") == "live"
    assert map_camera_to_scene_type(label="Public", replay="real-time",
                                    change_type="abrupt") == "live"
