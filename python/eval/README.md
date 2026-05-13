# nv-demo eval harness

Offline evaluation for `frame_description_udf` against the SoccerNet-v2
Real Madrid vs Bayern Munich match in `resource/`.

## Quickstart

```bash
cd python
# 1) one-time data prep
uv run python -m eval.cli.prepare_data
uv run python -m eval.cli.calibrate_clock --frames 5

# 2) run baseline eval
uv run python -m eval.cli.run_eval --name baseline

# 3) iterate on prompt → re-run, then compare
uv run python -m eval.cli.run_eval --name exp_clearer_events
uv run python -m eval.cli.compare baseline exp_clearer_events
```

See `docs/superpowers/specs/2026-05-11-frame-description-eval-harness-design.md`
for full design.
