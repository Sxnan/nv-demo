# NV Demo

基于开源 Apache Flink 1.20 的实时视频处理 pipeline。

接入实时视频流，对视频做切片、抽帧和压缩，生成解说内容，将解说音频与原始视频合成，输出可播放的视频流。

## 架构

```
HLS Source → 帧提取/压缩 → 解说生成 → 语音合成 → 音视频合流 → RTMP Sink
```

## 处理阶段

| 阶段 | 算子 | 说明 |
|------|------|------|
| Source | mediastream connector | 从 HLS 流读取视频，按固定时长切片 |
| 帧提取/压缩 | `ExtractAndCompressUDF` | GPU 视频解码 + 采样 + JPEG 压缩 |
| 解说生成 | `GenerateCommentaryUDF` | 根据帧图片生成解说词 |
| 语音合成 | `SynthesizeAudioUDF` | 将解说词转为语音 |
| 音视频合流 | `MuxVideoAudioUDF` | 合并原始视频 + 生成音频 |
| Sink | mediastream connector | 推送到 RTMP 服务器 |

## Schema

### source_segments

```sql
segment_id           STRING,
segment_start_ts     TIMESTAMP_LTZ(3),
segment_end_ts       TIMESTAMP_LTZ(3),
video_bytes          BYTES,
original_audio_bytes BYTES
```

### ExtractAndCompressUDF 输出

```
STRING (JSON array)
[
    {"frame_seq": 0, "frame_offset_ms": 0, "frame_bytes": "<base64 JPEG>"},
    ...
]
```

### encoded_output

```sql
segment_id          STRING,
segment_start_ts    TIMESTAMP_LTZ(3),
segment_end_ts      TIMESTAMP_LTZ(3),
encoded_video_bytes BYTES
```

## 运行

```bash
cd python

# 设置环境变量
export NV_SOURCE_URL="http://your-hls-server/stream.m3u8"
export NV_SINK_URL="rtmp://your-rtmp-server/live/stream"

# 运行 pipeline
python -m nv_demo

# 仅验证帧提取输出（不需要 RTMP sink）
python -m nv_demo.verify_extract
```

## 环境变量

| 变量 | 必需 | 说明 |
|------|------|------|
| `NV_SOURCE_URL` | 是 | HLS 流地址 (m3u8) |
| `NV_SINK_URL` | 完整 pipeline 时需要 | RTMP 推流地址 |
| `NV_CLIP_DURATION` | 否 | 切片时长（默认 `10 s`） |
| `NV_VERIFY_OUTPUT_DIR` | 否 | 验证作业输出目录（默认 `output/frames`） |
| `MEDIASTREAM_CONNECTOR_JAR` | 否 | connector JAR 路径（默认 `lib/flink-connector-mediastream-0.0.1.jar`） |

## 依赖

- Apache Flink 1.20 + PyFlink
- Python 3.10+
- NVIDIA GPU + CUDA
- `PyNvVideoCodec`, `cvcuda`, `nvidia-nvimgcodec`, `torch`, `av`

connector JAR 需放入 `lib/` 目录。
