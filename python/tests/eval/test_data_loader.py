import json
from pathlib import Path
import pytest
from eval.data_loader import LabeledEvent, load_v2, load_cameras, load_captions, load_all


@pytest.fixture
def tmp_resources(tmp_path):
    (tmp_path / "Labels-v2.json").write_text(json.dumps({
        "UrlLocal": "x", "gameHomeTeam": "Real Madrid", "gameAwayTeam": "Bayern Munich",
        "annotations": [
            {"gameTime": "1 - 00:00", "label": "Kick-off", "position": "0",
             "team": "away", "visibility": "not shown"},
            {"gameTime": "2 - 07:10", "label": "Goal", "position": "430040",
             "team": "away", "visibility": "visible"},
        ],
    }))
    (tmp_path / "Labels-cameras.json").write_text(json.dumps({
        "annotations": [
            {"change_type": "abrupt", "gameTime": "1 - 00:33", "position": "33603",
             "label": "Main camera center", "replay": "real-time"},
            {"change_type": "logo", "gameTime": "1 - 01:00", "position": "60000",
             "label": "Public", "replay": "replay"},
        ],
    }))
    (tmp_path / "Labels-caption.json").write_text(json.dumps({
        "annotations": [
            {"gameTime": "1 - 10:26", "label": "", "position": "626000",
             "description": "1H text", "visibility": "shown"},
            {"gameTime": "3 - 05:00", "label": "soccer-ball", "position": "300000",
             "description": "extra time goal — must be filtered"},
            {"gameTime": "5 - 00:00", "label": "whistle", "position": "0",
             "description": "extra-time over"},
        ],
    }))
    return tmp_path


def test_load_v2_parses_and_maps(tmp_resources):
    events = load_v2(tmp_resources / "Labels-v2.json", video_dir=tmp_resources)
    assert len(events) == 2
    assert events[0].half == 1
    assert events[0].position_ms == 0
    assert events[0].mapped_event_type == "kickoff"
    assert events[1].mapped_event_type == "goal"
    assert events[1].position_ms == 430040
    assert events[1].source == "v2"
    assert events[1].video_path.name == "2_720p.mp4"


def test_load_cameras_maps_scene_type(tmp_resources):
    events = load_cameras(tmp_resources / "Labels-cameras.json", video_dir=tmp_resources)
    assert len(events) == 2
    assert events[0].mapped_scene_type == "live"
    assert events[1].mapped_scene_type == "replay"


def test_load_captions_filters_extra_time(tmp_resources):
    events = load_captions(tmp_resources / "Labels-caption.json", video_dir=tmp_resources)
    assert len(events) == 1
    assert events[0].half == 1
    assert events[0].description_text == "1H text"


def test_load_all_combines_sources(tmp_resources):
    bundle = load_all(tmp_resources)
    assert len(bundle.v2) == 2
    assert len(bundle.cameras) == 2
    assert len(bundle.captions) == 1
