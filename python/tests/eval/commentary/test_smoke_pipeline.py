import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch


def _make_resp(text):
    r = MagicMock()
    r.choices = [MagicMock(message=MagicMock(content=text))]
    return r


def test_smoke_run_commentary_eval(tmp_path, monkeypatch):
    # 1) build minimal resource files
    resource = tmp_path / "resource"
    resource.mkdir()
    (resource / "Labels-v2.json").write_text(json.dumps({
        "UrlLocal": "x",
        "annotations": [
            {"gameTime": "1 - 00:15", "label": "Goal", "position": "15000",
             "team": "home", "visibility": "visible"},
        ],
    }))
    (resource / "Labels-cameras.json").write_text(json.dumps({"annotations": []}))
    (resource / "Labels-caption.json").write_text(json.dumps({"annotations": []}))
    (resource / "Labels.json").write_text(json.dumps({"annotations": []}))
    (resource / "1_720p.mp4").write_bytes(b"fake")
    (resource / "2_720p.mp4").write_bytes(b"fake")

    # 2) eval_segments.jsonl with one event seg + one empty seg
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "eval_segments.jsonl").write_text(
        json.dumps({"half": 1, "start_ms": 10_000, "end_ms": 20_000,
                    "video_path": str(resource / "1_720p.mp4"), "category": "event"}) + "\n" +
        json.dumps({"half": 1, "start_ms": 30_000, "end_ms": 40_000,
                    "video_path": str(resource / "1_720p.mp4"), "category": "empty"}) + "\n" +
        json.dumps({"half": 1, "start_ms": 50_000, "end_ms": 60_000,
                    "video_path": str(resource / "1_720p.mp4"), "category": "replay"}) + "\n"
    )

    # 3) frame_eval per_segment.jsonl (input to commentary)
    output_dir = tmp_path / "output"
    fe_dir = output_dir / "fake_frame_run"
    fe_dir.mkdir(parents=True)
    (fe_dir / "per_segment.jsonl").write_text(
        json.dumps({
            "segment_id": "h1_00010000", "category": "event",
            "gt_events": ["goal"], "pred_events": ["goal"],
            "result": [
                {"frame_seq": 0, "offset_ms": 0, "description": "进球瞬间，球员庆祝",
                 "event_type": ["goal"], "scene_type": "live",
                 "match_time": "00:15", "score": "1-0"},
            ],
        }) + "\n" +
        json.dumps({
            "segment_id": "h1_00030000", "category": "empty",
            "gt_events": [], "pred_events": [],
            "result": [
                {"frame_seq": 0, "offset_ms": 0, "description": "球员控球",
                 "event_type": None, "scene_type": "live",
                 "match_time": "00:35", "score": "1-0"},
            ],
        }) + "\n" +
        json.dumps({
            "segment_id": "h1_00050000", "category": "replay",
            "gt_events": [], "pred_events": [],
            "result": [
                {"frame_seq": 0, "offset_ms": 0, "description": "进球画面慢动作回放",
                 "event_type": None, "scene_type": "replay",
                 "match_time": "00:55", "score": "1-0"},
                {"frame_seq": 1, "offset_ms": 500, "description": "回放视角延续",
                 "event_type": None, "scene_type": "replay",
                 "match_time": "00:55", "score": "1-0"},
            ],
        }) + "\n"
    )

    monkeypatch.setenv("BAILIAN_APIKEY", "fake")
    monkeypatch.chdir(tmp_path)

    # Mock client: route by system prompt to commentary vs judge
    def _client_factory(*a, **kw):
        c = MagicMock()
        def _create(**call_kw):
            sys_msg = call_kw["messages"][0]["content"]
            if "评审" in sys_msg:
                # judge call — return structured JSON
                return _make_resp(json.dumps({
                    "factual_accuracy": 5, "event_coverage": 5,
                    "hallucination": False,
                    "events_mentioned": ["goal"], "events_missed": [],
                    "failure_modes": [],
                }))
            # commentary call — return brief commentary text
            return _make_resp("第 15 秒，主队首开纪录！")
        c.chat.completions.create.side_effect = _create
        return c

    with patch("eval.cli.run_commentary_eval.OpenAI", side_effect=_client_factory):
        from eval.cli import run_commentary_eval
        sys.argv = ["run_commentary_eval", "--name", "smoke",
                    "--frame-eval-name", "fake_frame_run",
                    "--resource-dir", str(resource),
                    "--data-dir", str(data_dir),
                    "--output-dir", str(output_dir),
                    "--cache-dir", str(tmp_path / ".cache")]
        run_commentary_eval.main()

    out = output_dir / "smoke"
    assert (out / "commentary_report.md").exists()
    assert (out / "commentary_report.json").exists()
    assert (out / "commentary_per_segment.jsonl").exists()
    report = json.loads((out / "commentary_report.json").read_text())
    assert report["name"] == "smoke"
    assert report["frame_source"] == "fake_frame_run"
    assert report["n_segments"] == 3
    assert report["n_events"] == 1   # only goal segment counts as event
    assert report["per_class_event_recall"]["goal"]["tp"] == 1
    # programmatic metrics surfaced in json
    assert "silence_metrics" in report
    assert report["silence_metrics"]["n_target"] == 1   # one empty seg
    assert "replay_metrics" in report
    assert report["replay_metrics"]["n_target"] == 1    # one non-live-dominant seg
    # Both the empty and replay-dominant fixture segments have no event_type set
    # → short-circuit returns "" without LLM call. The empty seg's "" counts as
    # silent; the replay seg's "" has no past markers (and isn't in n_target
    # for silence because category=replay, not empty).
    assert report["replay_metrics"]["n_past"] == 0
    assert report["silence_metrics"]["n_silent"] == 1
    # markdown contains the new section
    md = (out / "commentary_report.md").read_text()
    assert "Programmatic checks" in md
