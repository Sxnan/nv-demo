import json
import sys
from unittest.mock import patch, MagicMock


def _make_fake_response(payload):
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content=json.dumps(payload)))]
    return resp


def test_smoke_run_eval_with_mocked_vlm(tmp_path, monkeypatch):
    resource = tmp_path / "resource"
    resource.mkdir()
    (resource / "Labels-v2.json").write_text(json.dumps({
        "UrlLocal": "x", "annotations": [
            {"gameTime": "1 - 00:00", "label": "Kick-off", "position": "0",
             "team": "home", "visibility": "visible"},
            {"gameTime": "1 - 00:15", "label": "Goal", "position": "15000",
             "team": "away", "visibility": "visible"},
        ],
    }))
    (resource / "Labels-cameras.json").write_text(json.dumps({"annotations": [
        {"change_type": "abrupt", "gameTime": "1 - 00:05", "position": "5000",
         "label": "Main camera center", "replay": "real-time"},
    ]}))
    (resource / "Labels-caption.json").write_text(json.dumps({"annotations": [
        {"gameTime": "1 - 00:15", "label": "soccer-ball", "position": "15000",
         "description": "Test goal"},
    ]}))
    (resource / "Labels.json").write_text(json.dumps({"annotations": []}))
    (resource / "1_720p.mp4").write_bytes(b"fake")
    (resource / "2_720p.mp4").write_bytes(b"fake")

    fake_frames = [
        {"frame_seq": i, "frame_offset_ms": i * 500, "frame_bytes": b"f", "mime_type": "image/jpeg"}
        for i in range(40)
    ]

    monkeypatch.setenv("BAILIAN_APIKEY", "fake")
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "output"
    cache_dir = tmp_path / ".cache"
    frame_cache = tmp_path / ".framecache"

    # Patch both: the source module (used during prepare_data + first-import of run_eval)
    # and the run_eval module's own binding (in case it was imported before this test ran).
    from eval import frame_io as _frame_io_mod
    import eval.cli.run_eval as _run_eval_mod  # noqa: F401 ensures import happens before patch
    with patch("eval.frame_io.extract_half_frames_cached", return_value=fake_frames), \
         patch("eval.cli.run_eval.extract_half_frames_cached", return_value=fake_frames):
        # prepare data
        from eval.cli import prepare_data
        sys.argv = ["prepare_data", "--resource-dir", str(resource), "--data-dir", str(data_dir),
                    "--n-empty", "1", "--n-replay", "0"]
        prepare_data.main()
        assert (data_dir / "normalized_events.jsonl").exists()
        assert (data_dir / "eval_segments.jsonl").exists()

        # write fake convention
        (data_dir / "clock_convention.json").write_text(json.dumps({"convention": "continuous"}))

        # run eval with mocked client
        def _client_factory(*a, **kw):
            c = MagicMock()
            payload = [{"frame_seq": i, "offset_ms": fake_frames[i]["frame_offset_ms"],
                        "description": "x", "event_type": ["kickoff"] if i == 0 else None,
                        "event_confidence": "high", "scene_type": "live",
                        "match_time": "00:00", "score": "0-0"} for i in range(20)]
            c.chat.completions.create.side_effect = lambda **kw: _make_fake_response(
                {"factual_accuracy": 4, "entity_specificity": 3, "hallucination": False,
                 "reference_alignment": 4, "failure_modes": []}
                if "评审" in kw["messages"][0]["content"]
                else payload
            )
            return c

        with patch("eval.cli.run_eval.OpenAI", side_effect=_client_factory):
            from eval.cli import run_eval
            sys.argv = ["run_eval", "--name", "smoke",
                        "--resource-dir", str(resource), "--data-dir", str(data_dir),
                        "--cache-dir", str(cache_dir), "--frame-cache", str(frame_cache),
                        "--output-dir", str(output_dir), "--limit", "2"]
            run_eval.main()

    out = output_dir / "smoke"
    assert (out / "report.md").exists()
    assert (out / "report.json").exists()
    assert (out / "per_segment.jsonl").exists()
    assert (out / "failures" / "event_type_misses.md").exists()
    report = json.loads((out / "report.json").read_text())
    assert report["name"] == "smoke"
    assert "event_type" in report
