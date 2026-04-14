# -*- coding: utf-8 -*-
"""
视频音频合轨Flink作业示例

本示例演示如何在PyFlink作业中使用视频音频合轨UDF，并展示"延迟回连"模式：
中间算子只传递轻量数据（segment_id + audio_bytes），最后通过 join 回 source 获取 video_bytes，
避免在中间算子间传递大量视频字节数据。

## 功能说明

该Flink作业演示两种数据流的 join：
- source_segments: 包含 video_bytes（模拟原始视频源）
- narration_audio: 包含 generated_audio_bytes（模拟中间处理结果）

两个流都已经是 bytes 形式，通过 join 合并后再进行合轨。

## 环境要求

**重要**: 本示例依赖 NVIDIA GPU 环境，需要安装以下组件：

1. NVIDIA GPU 驱动
2. CUDA Toolkit
3. PyNvVideoCodec 库

安装 PyNvVideoCodec:
```bash
pip install PyNvVideoCodec
```

或在 pyproject.toml 中已配置，直接运行:
```bash
uv sync
```

## 使用方式

1. 安装依赖:
   ```bash
   cd /path/to/nv-demo/python
   uv sync
   ```

2. 运行示例:
   ```bash
   cd /path/to/nv-demo/python
   uv run python -m examples.mux_example <video_file> <audio_file> [output_file]
   ```

   示例:
   ```bash
   uv run python -m examples.mux_example input.mp4 audio.wav output.mp4
   ```

## 数据流

实际 job.py 中的数据流：

source_segments ──► [抽帧 ─► 压缩 ─► 生成解说 ─► 语音合成] ──► narration_audio
      │                                                         │
      │ (video_bytes 保留在 source，                            │ (只有 segment_id +
      │  不随中间算子传递)                                       │  generated_audio_bytes)
      │                                                         │
      └───────────────────── join by segment_id ────────────────┘
                                   │
                          mux_inputs
                          (video_bytes +
                           generated_audio_bytes)
                                   │
                          encoded_segments
                             (mux结果)

## 设计说明

此示例展示"延迟回连"模式：
- source_segments 保留 video_bytes，不随中间算子传递
- narration_audio 只包含轻量数据（segment_id + generated_audio_bytes）
- 通过 join 重新获取 video_bytes，减少中间算子的数据传输开销

注：由于 from_elements 不支持 BYTES 类型，本示例用文件路径模拟，
    但在 join 之前就读取为 bytes，以模拟真实场景。
"""

import os
import sys

# 确保模块可以被正确导入
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyflink.datastream import StreamExecutionEnvironment
from pyflink.table import DataTypes, StreamTableEnvironment
from pyflink.table.expressions import col
from pyflink.table.udf import udf

from operators.mux_udf import MuxConfig, create_mux_video_audio_udf


# ── UDF: 读取文件 ────────────────────────────────────────────────────────────

@udf(result_type=DataTypes.BYTES())
def read_file_udf(file_path: str) -> bytes:
    """
    读取文件并返回字节数据

    Args:
        file_path: 文件路径

    Returns:
        文件字节数据
    """
    if file_path is None or not os.path.exists(file_path):
        return None

    with open(file_path, "rb") as f:
        return f.read()


# ── UDF: 保存视频文件 ────────────────────────────────────────────────────────

OUTPUT_DIR = "output"


@udf(result_type=DataTypes.STRING())
def save_video_udf(video_bytes: bytes, filename: str) -> str:
    """
    将视频字节数据保存到本地文件

    Args:
        video_bytes: 视频字节数据
        filename: 文件名

    Returns:
        保存的文件路径
    """
    if video_bytes is None:
        return None

    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 生成文件路径
    file_path = os.path.join(OUTPUT_DIR, filename)

    # 写入文件
    with open(file_path, "wb") as f:
        f.write(video_bytes)

    return file_path


def main() -> None:
    # 解析命令行参数
    if len(sys.argv) < 3:
        print("用法: python -m examples.mux_example <video_file> <audio_file> [output_file]")
        print("示例: python -m examples.mux_example input.mp4 audio.wav output.mp4")
        sys.exit(1)

    video_path = sys.argv[1]
    audio_path = sys.argv[2]
    output_filename = sys.argv[3] if len(sys.argv) > 3 else "muxed_output.mp4"

    # 检查输入文件是否存在
    if not os.path.exists(video_path):
        print(f"错误: 视频文件不存在: {video_path}")
        sys.exit(1)
    if not os.path.exists(audio_path):
        print(f"错误: 音频文件不存在: {audio_path}")
        sys.exit(1)

    print(f"视频文件: {video_path}")
    print(f"音频文件: {audio_path}")

    # 创建Flink执行环境
    env = StreamExecutionEnvironment.get_execution_environment()
    t_env = StreamTableEnvironment.create(env)

    # ── Mux Configuration ─────────────────────────────────────────────────────

    mux_config = MuxConfig(
        output_format="mp4"
    )
    mux_video_audio_udf = create_mux_video_audio_udf(mux_config)

    # ── Source 1: source_segments ─────────────────────────────────────────────

    # 模拟 job.py 中的 source_segments 表
    # 实际场景：video_bytes 来自上游 source connector
    # 此处：用文件路径模拟，但立即转换为 bytes
    source_segments = (
        t_env.from_elements(
            [
                ("segment_001", video_path),
            ],
            schema=["segment_id", "video_path"]
        )
        .add_columns(read_file_udf(col("video_path")).alias("video_bytes"))
        .select(col("segment_id"), col("video_bytes"))
    )
    t_env.create_temporary_view("source_segments", source_segments)

    # ── Source 2: narration_audio ─────────────────────────────────────────────

    # 模拟 job.py 中的 narration_audio 表
    # 实际场景：generated_audio_bytes 来自中间算子（TTS）的输出
    # 中间算子不传递 video_bytes，只传递 segment_id 用于后续 join
    narration_audio = (
        t_env.from_elements(
            [
                ("segment_001", audio_path, output_filename),
            ],
            schema=["segment_id", "audio_path", "output_filename"]
        )
        .add_columns(read_file_udf(col("audio_path")).alias("generated_audio_bytes"))
        .select(col("segment_id"), col("generated_audio_bytes"), col("output_filename"))
    )
    t_env.create_temporary_view("narration_audio", narration_audio)

    # ── Sink: 合轨结果 ────────────────────────────────────────────────────────

    t_env.execute_sql("""
        CREATE TABLE mux_sink (
            segment_id STRING,
            output_filename STRING,
            file_path STRING
        ) WITH (
            'connector' = 'print'
        )
    """)

    # ── Join: 通过 segment_id 关联回 source_segments ─────────────────────────

    # 这是"延迟回连"模式的关键：
    # - source_segments 包含 video_bytes（从开始就存在）
    # - narration_audio 只包含 segment_id + generated_audio_bytes（中间处理结果）
    # - 通过 join 获取 video_bytes，避免中间算子传递大量视频数据
    mux_inputs = (
        t_env.from_path("source_segments")
        .join(
            t_env.from_path("narration_audio").rename_columns(col("segment_id").alias("_segment_id")),
            col("segment_id") == col("_segment_id"),
        )
        .select(
            col("segment_id"),
            col("video_bytes"),
            col("generated_audio_bytes"),
            col("output_filename"),
        )
    )

    # ── Mux处理流程 ───────────────────────────────────────────────────────────

    result = (
        mux_inputs
        # 合轨视频和音频
        .add_columns(mux_video_audio_udf(col("video_bytes"), col("generated_audio_bytes")).alias("encoded_video_bytes"))
        # 保存输出文件
        .add_columns(save_video_udf(col("encoded_video_bytes"), col("output_filename")).alias("file_path"))
        .select(
            col("segment_id"),
            col("output_filename"),
            col("file_path")
        )
    )

    # 写入sink
    result.execute_insert("mux_sink").wait()

    print(f"合轨作业执行完成，输出文件保存在 {OUTPUT_DIR}/{output_filename}")


if __name__ == "__main__":
    main()
