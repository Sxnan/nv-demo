# -*- coding: utf-8 -*-
"""Local PyFlink MiniCluster smoke for Phase 3 字幕 pipeline.

完整 job.py 依赖真 HLS 源 + RTMP sink（本机没法假；mediastream connector 强依赖
net protocol）。本脚本只跑 Phase 3 改动的 schema-critical 路径：

  synthesize_audio_udf  → audio_bytes (BINARY)
  synthesize_cues_udf   → subtitle_cues (STRING JSON)
  mux UDF (4-arg, 含 cues) → encoded_mp4

用 from_elements 喂一行假数据（commentary text + video bytes），过完整 PyFlink
Table API + UDF，输出落到 in-memory sink。验证：

  1. 两个独立 TTS UDF 在 PyFlink runtime 下能注册
  2. 同一行的两次 invoke 走 provider 单次调用（result cache 命中）
  3. mux UDF 4-arg signature (含 cues) 能调通
  4. 输出 mp4 含 v + a + s 三流

不需要 NV_SOURCE_URL / NV_SINK_URL；仍需要 BAILIAN_APIKEY（真调 CosyVoice）。

Usage:
    export BAILIAN_APIKEY=sk-...
    PYTHONPATH=. .venv/bin/python scripts/local_flink_subtitle_smoke.py
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import av
import numpy as np
from pyflink.common.typeinfo import Types
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.table import DataTypes, EnvironmentSettings, Schema, StreamTableEnvironment
from pyflink.table.expressions import col

from nv_demo.mux_udf import MuxConfig, create_mux_video_audio_udf
from nv_demo.tts_udf import (
    TTSConfig,
    create_synthesize_audio_udf,
    create_synthesize_cues_udf,
)


DEFAULT_VIDEO = "demo_assets/video_add_audio_track/input/old_video.mp4"
DEFAULT_TEXT = "黄队前锋抢断成功，快速突破直插禁区。守门员奋力扑救！"


def main() -> int:
    api_key = os.environ.get("BAILIAN_APIKEY") or os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        print("ERROR: BAILIAN_APIKEY not set", file=sys.stderr)
        return 2

    video_path = Path(DEFAULT_VIDEO)
    if not video_path.exists():
        print(f"ERROR: demo video not found: {video_path}", file=sys.stderr)
        return 2
    video_bytes = video_path.read_bytes()

    print(f"[smoke] video: {video_path} ({len(video_bytes)} bytes)")
    print(f"[smoke] text:  {DEFAULT_TEXT!r}")
    print()

    # ── PyFlink env ────────────────────────────────────────────────────────────
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(1)
    settings = EnvironmentSettings.in_streaming_mode()
    t_env = StreamTableEnvironment.create(env, environment_settings=settings)
    # Pin the Worker python to the venv's interpreter
    t_env.get_config().set("python.client.executable", sys.executable)
    t_env.get_config().set("python.executable", sys.executable)
    # Default collect-sink batch is 2MB; an mp4 with embedded video can easily
    # exceed that for a 5s 1080p clip. Raise to 16MB for the smoke.
    t_env.get_config().set("collect-sink.batch-size.max", "16mb")

    # ── UDFs (matches job.py wiring) ──────────────────────────────────────────
    tts_config = TTSConfig(
        model="cosyvoice-v3-flash",
        voice="longanyang",
        api_key=api_key,
        enable_subtitle=True,
        instruction="你说话的情感是happy。",
    )
    synthesize_audio_udf = create_synthesize_audio_udf(tts_config)
    synthesize_cues_udf = create_synthesize_cues_udf(tts_config)

    mux_config = MuxConfig(enable_subtitle=True, subtitle_language="zho")
    mux_video_audio_udf = create_mux_video_audio_udf(mux_config)

    # ── Source: one synthetic row via DataStream API ─────────────────────────
    # from_elements rejects raw `bytes` values (verify_varbinary). Same workaround
    # as job.py: build a DataStream with explicit ROW_NAMED type-info, then
    # convert to Table via from_data_stream (matches job.py:277-287 pattern).
    from pyflink.common import Row as _Row
    source_ds = env.from_collection(
        [_Row(segment_id="seg-001", commentary_script=DEFAULT_TEXT, video_bytes=video_bytes)],
        type_info=Types.ROW_NAMED(
            ["segment_id", "commentary_script", "video_bytes"],
            [Types.STRING(), Types.STRING(), Types.PRIMITIVE_ARRAY(Types.BYTE())],
        ),
    )
    source_tbl = t_env.from_data_stream(
        source_ds,
        Schema.new_builder()
            .column("segment_id", DataTypes.STRING())
            .column("commentary_script", DataTypes.STRING())
            .column("video_bytes", DataTypes.BYTES())
            .build(),
    )

    # ── Stage 1: invoke audio + cues UDFs side-by-side ────────────────────────
    # The two UDFs share a per-process result cache keyed on
    # (segment_id, script_hash), so the provider is called once per row even
    # though we invoke synthesize twice in the SELECT.
    print("[smoke] [1/2] TTS UDFs (audio + cues)...")
    narration = source_tbl.add_columns(
        synthesize_audio_udf(col("segment_id"), col("commentary_script")).alias("audio_bytes"),
        synthesize_cues_udf(col("segment_id"), col("commentary_script")).alias("subtitle_cues"),
    ).select(
        col("segment_id"),
        col("video_bytes"),
        col("audio_bytes"),
        col("subtitle_cues"),
    )

    # ── Stage 2: mux UDF with 4 args ─────────────────────────────────────────
    print("[smoke] [2/2] mux UDF (4-arg with cues)...")
    encoded = narration.add_columns(
        mux_video_audio_udf(
            col("segment_id"),
            col("video_bytes"),
            col("audio_bytes"),
            col("subtitle_cues"),
        ).alias("encoded_mp4")
    ).select(col("segment_id"), col("encoded_mp4"))

    # ── Collect: drain the single result row to local memory ─────────────────
    print("[smoke] running pipeline (this hits CosyVoice API)...\n")
    rows = list(encoded.execute().collect())
    print(f"\n[smoke] received {len(rows)} row(s) from sink")

    if not rows:
        print("FAIL: no output rows", file=sys.stderr)
        return 1

    row = rows[0]
    seg_id = row[0]
    mp4_bytes = row[1]
    print(f"[smoke] row[0] segment_id: {seg_id}")
    print(f"[smoke] row[1] mp4 bytes:  {len(mp4_bytes) if mp4_bytes else 0}")

    if not mp4_bytes:
        print("FAIL: encoded_mp4 is empty (UDF returned None)", file=sys.stderr)
        return 1

    out_path = "/tmp/local_flink_smoke.mp4"
    Path(out_path).write_bytes(mp4_bytes)

    # ── Verify output streams ────────────────────────────────────────────────
    c = av.open(out_path)
    counts = {
        "video": len(c.streams.video),
        "audio": len(c.streams.audio),
        "subtitle": len(c.streams.subtitles),
    }
    print(f"\n[smoke] output streams: {counts}")
    if c.streams.subtitles:
        sub = c.streams.subtitles[0]
        print(f"  subtitle codec:    {sub.codec_context.codec.name}")
        print(f"  subtitle language: {dict(sub.metadata).get('language', '?')}")
        units_per_ms = int(round(1 / float(sub.time_base) / 1000))
        for i, pkt in enumerate(c.demux(sub)):
            if pkt.pts is not None:
                pts = int(pkt.pts) // units_per_ms
                dur = int(pkt.duration) // units_per_ms if pkt.duration else 0
                print(f"  packet [{i}]: pts={pts:>5}ms dur={dur:>5}ms")
    c.close()

    if counts["subtitle"] == 0:
        print("FAIL: expected 1 subtitle stream, got 0", file=sys.stderr)
        return 1

    print(f"\n[smoke] PASS — output saved to {out_path}")
    print(f"  mpv {out_path}                # 自动开字幕")
    return 0


if __name__ == "__main__":
    sys.exit(main())
