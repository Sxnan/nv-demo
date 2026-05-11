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

**实现状态**：已实现 `synthesize_audio_udf`，基于千问 TTS API 进行语音合成。

#### TTS UDF 使用方式

```python
from operators.tts_udf import TTSConfig, create_synthesize_audio_udf

# 配置TTS参数
tts_config = TTSConfig(
    model="qwen3-tts-flash",      # 必填：TTS模型名称
    voice="Peter",                 # 必填：音色名称
    api_key=os.getenv("BAILIAN_APIKEY"),  # 可选：默认从环境变量读取
    language_type="Chinese",       # 可选：语言类型
    instructions="把时长控制在接近但不超过5秒",  # 可选：指令控制
)

# 创建UDF
synthesize_audio_udf = create_synthesize_audio_udf(tts_config)
```

#### TTSConfig 参数说明

| 参数 | 必填/可选 | 说明 |
|------|----------|------|
| `model` | 必填 | TTS模型名称，如 `qwen3-tts-flash`、`qwen3-tts-instruct-flash` |
| `voice` | 必填 | 音色名称，如 `Peter`、`Cherry` |
| `api_key` | 可选 | 百炼API密钥，默认从 `BAILIAN_APIKEY` 环境变量读取 |
| `base_url` | 可选 | API服务地址，默认北京地域 |
| `language_type` | 可选 | 语言类型（建议与文本语种一致），不指定则自动检测 |
| `instructions` | 可选 | 指令控制，仅配合 `qwen3-tts-instruct-flash` 模型使用 |
| `download_timeout` | 可选 | 音频下载超时时间（秒），默认30 |

#### TTS 示例程序

项目提供了独立的 TTS 示例程序 `examples/tts_example.py`：

```bash
# 设置API Key
export BAILIAN_APIKEY="你的百炼API密钥"

# 运行示例
cd python
uv run python -m examples.tts_example
```

示例程序会将合成的音频保存到 `output/` 目录下。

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

## 可选：交互式解说（用户文本输入）

支持两类命令：

- `question`：一次性提问。挂在 `pending_questions` 队列里，**下一个进入 commentary
  阶段的 segment** 取走并在解说开头先简短回答（list state，FIFO，drain-once）
- `style`：风格指令，覆盖 `style_state`，影响**之后所有 segment** 直到下次 style 命令
  覆盖（value state，latest-wins）

接入方式：用 `NV_COMMAND_SOCKET=host:port` 启用。job 用 PyFlink 内置
socketTextStream（unbounded Java SourceFunction），监听 `<type>\t<text>` 行，
pipeline 跑起来之后任意时刻发送都能被下一个 segment 看到。

可选 `NV_STREAM_ID=<id>` 指定这条 job 处理的直播源标识符（CoProcess 用它把
seg / cmd 状态隔离到对应直播源）。不设置时从 `NV_SOURCE_URL` 末段派生一个
稳定 ID。多直播源场景下需要每条 job 一个独立的 stream_id。

```bash
# Terminal 1: 起一个监听器（job 启动前先起）
mkfifo /tmp/cmd_pipe                              # 一次性，已有可跳过
nc -l 9999 < /tmp/cmd_pipe &

# Terminal 2: 启动 job
NV_COMMAND_SOCKET=127.0.0.1:9999 uv run python main.py

# Terminal 3: 演示用——按 TSV 里的 offset 时序回放
./examples/cmd_socket_replay.sh examples/sample_commands.tsv > /tmp/cmd_pipe

# 或者随手发一条
printf "question\t现在比分多少？\n" > /tmp/cmd_pipe
```

### 命令格式

socket 上每行 `<type>\t<text>`，`#` 开头的行视为注释。replay 用的 TSV
（`python/examples/sample_commands.tsv`）多一列 offset：
`<offset_seconds>\t<type>\t<text>`，由 `cmd_socket_replay.sh` 按 offset 时序
转写到 socket。

不设置 `NV_COMMAND_SOCKET` 时，pipeline 行为等价于无交互的现有实现。

## 当前仓库

当前仓库已实现视频音频合轨功能，其他模块仍为 POC 骨架。

```bash
uv sync
uv run python main.py
```

## 本地模型使用

### 模型管理工具

项目提供 `scripts/model_tool.py` 用于下载和打包 HuggingFace 模型：

```bash
# 从 HuggingFace 下载模型到本地目录
python scripts/model_tool.py download Qwen/Qwen2.5-1.5B-Instruct ./models/qwen2.5-1.5b

# 将本地模型目录打包为 tar.gz（便于分发）
python scripts/model_tool.py pack ./models/qwen2.5-1.5b ./models/qwen2.5-1.5b.tar.gz

# 下载并一步打包
python scripts/model_tool.py download Qwen/Qwen2.5-1.5B-Instruct ./models/qwen2.5-1.5b.tar.gz

# 查看压缩包内容
python scripts/model_tool.py info ./models/qwen2.5-1.5b.tar.gz
```

> 下载时设置 `HF_ENDPOINT=https://hf-mirror.com` 可使用国内镜像加速。

### 在 TTS Demo 中使用本地模型

指定 `--adjust-model-path` 即可使用本地模型，支持目录或压缩包：

```bash
# 使用本地目录
python scripts/tts_job_demo.py --target-duration 10 \
    --adjust-model-path ./models/qwen2.5-1.5b \
    --adjust-backend transformers-cpu

# 使用压缩包（首次使用时自动解压到同级目录）
python scripts/tts_job_demo.py --target-duration 10 \
    --adjust-model-path ./models/qwen2.5-1.5b-instruct.tar.gz \
    --adjust-backend transformers-cpu
```

指定 `--adjust-model-path` 后，`--adjust-model` 参数可省略。

### 在主流水线中使用本地模型

通过环境变量 `NV_ADJUST_MODEL_PATH` 指定：

```bash
export NV_ADJUST_MODEL_PATH=./models/qwen2.5-1.5b-instruct.tar.gz
export NV_ADJUST_BACKEND=transformers-cpu
uv run python main.py
```
