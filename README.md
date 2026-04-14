# NV Demo

`nv-demo` 是一个用于演示实时赛事视频解说链路的 Flink + NVIDIA demo 项目。

它会接入实时视频流，对视频做切片、抽帧和压缩，基于比赛画面生成解说内容，并将新生成的解说音频与原始视频重新合成，输出可播放的新视频流。

## 架构

```mermaid
flowchart LR
    A["Source<br/>video bytes + audio bytes + timestamps"]
    B["Video preprocess<br/>segment / frame extraction / compression"]
    C["Flink Agents<br/>generate commentary text"]
    D["Flink AI Function<br/>text to speech"]
    E["Video-audio join<br/>remux original video + generated audio"]
    F["Sink<br/>output playable stream"]

    A --> B
    B --> C
    C --> D
    D --> E
    A --> E
    E --> F
```

## 处理阶段

### 1. `source_segments`

source 输出已经切好的 segment 记录。

职责：

- 每行代表一个切好的音视频片段
- 提供原始视频字节和原始音频字节
- 提供该片段的起止时间

### 2. `extracted_frames`

抽帧阶段把一个 segment 展开成多行帧数据。

职责：

- 保持一行一帧
- 透传 segment 上下文
- 输出帧序号和相对 segment 起点的时间偏移

### 3. `compressed_frames`

压缩阶段逐帧处理抽取出的帧数据。

职责：

- 保持一行一帧的数据模型不变
- 输出压缩后的帧字节
- 与抽帧保持解耦，便于后续复用

### 4. `agent_inputs`

该阶段把逐帧数据重新聚合为 agent 的 segment 级输入。

职责：

- 按 `segment_id` 对帧进行聚合
- 产出有序的 `frames` 集合
- 保留 segment 上下文，避免下游再额外回连 source

### 5. `agent_outputs`

Flink agent 负责生成解说词。

职责：

- 消费聚合后的帧集合
- 输出 `commentary_script`
- 保留 segment 上下文

### 6. `narration_audio`

该阶段把解说词转换为音频字节。

职责：

- 消费 `commentary_script`
- 输出生成的解说音频
- 保留 segment 上下文，供后续对齐和编码使用

### 7. `mux_inputs`

该阶段把原始视频片段和生成的解说音频做对齐，得到合轨入参。

职责：

- 按 `segment_id` 对 `source_segments` 和 `narration_audio` 做 join
- 产成合轨阶段需要的完整输入资产
- 避免在其他阶段再引入额外双流 join

**设计模式：延迟回连**

此阶段采用"延迟回连"模式：
- `source_segments` 从开始就保留 `video_bytes`
- 中间算子（抽帧、压缩、生成解说、语音合成）不传递 `video_bytes`，只传递 `segment_id` 和轻量数据
- `narration_audio` 只包含 `segment_id` + `generated_audio_bytes`
- 通过 join 重新获取 `video_bytes`，避免在中间算子间传递大量视频数据

在流模式下，由于 `segment_id` 是唯一键，Regular Join 的 state 大小可控（每个 segment_id 最多存两条记录）。

### 8. `encoded_segments`

合轨阶段将视频和音频合并，输出最终可以写入 sink 的视频片段。

职责：

- 消费视频字节和音频字节
- 输出合轨后的媒体字节
- 保留 sink 需要的片段上下文字段

**实现状态**：已实现 `mux_video_audio_udf`，基于 PyNvVideoCodec 进行视频音频合轨。

#### Mux UDF 使用方式

```python
from operators.mux_udf import MuxConfig, create_mux_video_audio_udf

# 配置合轨参数
mux_config = MuxConfig(
    output_format="mp4"  # 可选：输出容器格式，默认 mp4
)

# 创建UDF
mux_video_audio_udf = create_mux_video_audio_udf(mux_config)
```

#### 环境要求

合轨 UDF 依赖 NVIDIA GPU 环境，需要安装：

1. NVIDIA GPU 驱动
2. CUDA Toolkit
3. PyNvVideoCodec 库

安装 PyNvVideoCodec:
```bash
pip install PyNvVideoCodec
```

#### Mux 示例程序

项目提供了独立的合轨示例程序 `examples/mux_example.py`：

```bash
# 运行示例
cd python
uv run python -m examples.mux_example <video_file> <audio_file> [output_file]
```

示例：
```bash
uv run python -m examples.mux_example demo/input/video.mp4 demo/input/audio.wav output.mp4
```

示例程序会将合轨后的视频保存到 `output/` 目录下。

## Schema

### `source_segments`

```sql
segment_id STRING,
segment_start_ts TIMESTAMP_LTZ(3),
segment_end_ts TIMESTAMP_LTZ(3),
video_bytes BYTES,
original_audio_bytes BYTES
```

### `extracted_frames`

```sql
segment_id STRING,
segment_start_ts TIMESTAMP_LTZ(3),
segment_end_ts TIMESTAMP_LTZ(3),
frame_seq INT,
frame_offset_ms BIGINT,
frame_bytes BYTES
```

### `compressed_frames`

```sql
segment_id STRING,
segment_start_ts TIMESTAMP_LTZ(3),
segment_end_ts TIMESTAMP_LTZ(3),
frame_seq INT,
frame_offset_ms BIGINT,
frame_bytes BYTES
```

### `agent_inputs`

```sql
segment_id STRING,
segment_start_ts TIMESTAMP_LTZ(3),
segment_end_ts TIMESTAMP_LTZ(3),
frames ARRAY<ROW<
    frame_seq INT,
    frame_offset_ms BIGINT,
    frame_bytes BYTES
>>
```

### `agent_outputs`

```sql
segment_id STRING,
segment_start_ts TIMESTAMP_LTZ(3),
segment_end_ts TIMESTAMP_LTZ(3),
commentary_script STRING
```

### `narration_audio`

```sql
segment_id STRING,
segment_start_ts TIMESTAMP_LTZ(3),
segment_end_ts TIMESTAMP_LTZ(3),
generated_audio_bytes BYTES
```

### `mux_inputs`

```sql
segment_id STRING,
segment_start_ts TIMESTAMP_LTZ(3),
segment_end_ts TIMESTAMP_LTZ(3),
video_bytes BYTES,
generated_audio_bytes BYTES
```

### `encoded_segments`

```sql
segment_id STRING,
segment_start_ts TIMESTAMP_LTZ(3),
segment_end_ts TIMESTAMP_LTZ(3),
encoded_video_bytes BYTES
```

## 当前仓库

当前仓库已实现视频音频合轨功能，其他模块仍为 POC 骨架。

```bash
uv sync
uv run python main.py
```
