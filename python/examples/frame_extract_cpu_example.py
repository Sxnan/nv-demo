# -*- coding: utf-8 -*-
"""
CPU 抽帧 + 压缩 PyFlink 作业示例

演示在**无 NVIDIA GPU** 的环境下使用 frame_extract 模块，走 PyAV + Pillow 纯 CPU 路径：
  mp4 bytes → PyAV decode → numpy ndarray → Pillow resize + JPEG → 落地磁盘

参考 `mux_example.py` / `tts_example.py` 的组织方式，使用 PyFlink Table API。
与这两个 example 的关键区别：本 example 不依赖 NVIDIA 库（PyNvVideoCodec/cvcuda/nvimgcodec），
所以在开发者本机 / CPU-only 节点上即可跑通。

## 使用方式

```bash
cd /path/to/nv-demo/python
uv run python -m examples.frame_extract_cpu_example demo_assets/frame_extract/input/bbb_10s_1080p.mp4
```

可选参数：

```
--out-dir output/cpu_frames   输出目录，默认 output/cpu_frames
--sample-fps 2.0              采样频率（每秒抽几帧）
--strategy uniform_fps         采样策略: uniform_fps | uniform_n | interval | keyframe
--target-height 720           resize 目标高
--target-width 1280           resize 目标宽
```

## 数据流

```
source (segment_id, video_bytes)
      │
      │ join_lateral(extract_frames_udtf)  ← PyAV 解码每帧 → raw RGB bytes
      ▼
(segment_id, frame_seq, frame_offset_ms, frame_height, frame_width, frame_bytes)
      │
      │ add_columns(compress_frame_udf)    ← Pillow resize + JPEG 编码
      ▼
(segment_id, frame_seq, jpeg_bytes, jpeg_size, jpeg_quality)
      │
      │ add_columns(save_jpeg_udf)         ← 写到 out_dir/<segment>/frame_XXXX.jpg
      ▼
print_sink
```
"""

import argparse
import os
import pathlib
import sys

# 确保模块可以被正确导入
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyflink.datastream import StreamExecutionEnvironment
from pyflink.table import DataTypes, StreamTableEnvironment
from pyflink.table.expressions import col
from pyflink.table.udf import udf

from frame_extract.common.config import ExtractionConfig
from frame_extract.flink.operators import (
    make_extract_frames_udtf,
    make_compress_frame_udf,
)


def _build_save_jpeg_udf(out_dir: pathlib.Path):
    """Factory: UDF that writes JPEG bytes to disk and returns the file path."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    @udf(result_type=DataTypes.STRING())
    def save_jpeg_udf(segment_id: str, frame_seq: int, jpeg_bytes: bytes) -> str:
        if not jpeg_bytes:
            return ""
        seg_dir = out_dir / segment_id
        seg_dir.mkdir(parents=True, exist_ok=True)
        file_path = seg_dir / f"frame_{int(frame_seq):04d}.jpg"
        with open(file_path, "wb") as f:
            f.write(jpeg_bytes)
        return str(file_path)

    return save_jpeg_udf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video_path", help="输入 mp4 视频路径")
    parser.add_argument("--out-dir", default="output/cpu_frames", help="JPEG 输出目录")
    parser.add_argument("--sample-fps", type=float, default=2.0, help="目标采样频率 (uniform_fps 策略)")
    parser.add_argument(
        "--strategy", default="uniform_fps",
        choices=("uniform_fps", "uniform_n", "interval", "keyframe"),
        help="采样策略",
    )
    parser.add_argument("--sample-n", type=int, default=10, help="uniform_n 策略下的采样帧数")
    parser.add_argument("--target-height", type=int, default=720)
    parser.add_argument("--target-width", type=int, default=1280)
    parser.add_argument(
        "--segment-id", default="segment_001",
        help="segment 标识（仅一个切片时用，输出目录为 out_dir/<segment_id>/）",
    )
    args = parser.parse_args()

    video_path = pathlib.Path(args.video_path)
    if not video_path.exists():
        print(f"错误: 视频文件不存在: {video_path}", file=sys.stderr)
        sys.exit(1)
    video_bytes = video_path.read_bytes()
    out_dir = pathlib.Path(args.out_dir)
    print(f"输入: {video_path} ({len(video_bytes):,} bytes)")
    print(f"输出目录: {out_dir}/{args.segment_id}/")

    env = StreamExecutionEnvironment.get_execution_environment()
    # CPU example 不需要高并发；单并行度便于本地排查
    env.set_parallelism(1)
    t_env = StreamTableEnvironment.create(env)

    cfg = ExtractionConfig(
        backend="cpu",                       # 关键：本 example 的核心
        strategy=args.strategy,
        sample_fps=args.sample_fps,
        sample_n=args.sample_n,
        target_height=args.target_height,
        target_width=args.target_width,
    )
    cfg.validate()

    # Flink operators 在 CPU backend 下强制 zero_copy=False
    extract_udtf = make_extract_frames_udtf(cfg, zero_copy=False)
    compress_udf = make_compress_frame_udf(cfg, zero_copy=False)
    save_jpeg_udf = _build_save_jpeg_udf(out_dir)

    # ── Source: 单 segment，用 from_elements 注入 (segment_id, video_bytes) ─────
    source = t_env.from_elements(
        [(args.segment_id, video_bytes)],
        schema=["segment_id", "video_bytes"],
    )
    t_env.create_temporary_view("source_segments", source)

    # ── Sink ───────────────────────────────────────────────────────────────────
    t_env.execute_sql(
        """
        CREATE TABLE print_sink (
            segment_id  STRING,
            frame_seq   INT,
            jpeg_size   BIGINT,
            jpeg_quality INT,
            file_path   STRING
        ) WITH ('connector' = 'print')
        """
    )

    # ── Pipeline: extract(UDTF) → compress(UDF) → save(UDF) ────────────────────
    frames = (
        t_env.from_path("source_segments")
        .join_lateral(
            extract_udtf(col("video_bytes")).alias(
                "frame_seq", "frame_offset_ms", "frame_height", "frame_width", "frame_bytes",
            )
        )
        .add_columns(
            compress_udf(col("frame_bytes"), col("frame_height"), col("frame_width")).alias("compressed")
        )
        .select(
            col("segment_id"),
            col("frame_seq"),
            col("compressed").get("jpeg_bytes").alias("jpeg_bytes"),
            col("compressed").get("jpeg_quality").alias("jpeg_quality"),
            col("compressed").get("jpeg_size").alias("jpeg_size"),
        )
        .add_columns(
            save_jpeg_udf(col("segment_id"), col("frame_seq"), col("jpeg_bytes")).alias("file_path")
        )
        .select(
            col("segment_id"),
            col("frame_seq"),
            col("jpeg_size"),
            col("jpeg_quality"),
            col("file_path"),
        )
    )

    frames.execute_insert("print_sink").wait()
    print(f"\n完成。输出在 {out_dir}/{args.segment_id}/frame_*.jpg")


if __name__ == "__main__":
    main()
