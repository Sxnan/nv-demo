# NV Demo

基于开源 Apache Flink 1.20 的实时视频处理 pipeline。

接入实时视频流，对视频做切片、抽帧和压缩，生成解说内容，将解说音频与原始视频合成，输出可播放的视频流。

## 架构

```
HLS Source → 帧提取/压缩 → 解说生成 → 语音合成 → 音视频合流 → RTMP Sink
```

## 处理阶段

| 阶段 | 算子 | 说明 | 状态 |
|------|------|------|------|
| Source | mediastream connector | 从 HLS 流读取视频，按固定时长切片 | — |
| 帧提取/压缩 | `ExtractAndCompressUDF` | GPU 视频解码 + 采样 + JPEG 压缩 | ✅ 已实现 |
| 解说生成 | `GenerateCommentaryUDF` | 根据帧图片生成解说词 | stub |
| 语音合成 | `SynthesizeAudioUDF` | 将解说词转为语音 | stub |
| 音视频合流 | `MuxVideoAudioUDF` | 合并原始视频 + 生成音频 | stub |
| Sink | mediastream connector | 推送到 RTMP 服务器 | — |

`ExtractAndCompressUDF` 由 `frame_extract/` 子包实现（NVDEC + CV-CUDA + nvImageCodec），见下文「`frame_extract` 子包」。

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

### Pipeline

| 变量 | 必需 | 说明 |
|------|------|------|
| `NV_SOURCE_URL` | 是 | HLS 流地址 (m3u8) |
| `NV_SINK_URL` | 完整 pipeline 时需要 | RTMP 推流地址 |
| `NV_CLIP_DURATION` | 否 | 切片时长（默认 `10 s`） |
| `NV_VERIFY_OUTPUT_DIR` | 否 | 验证作业输出目录（默认 `output/frames`） |
| `MEDIASTREAM_CONNECTOR_JAR` | 否 | connector JAR 路径（默认 `lib/flink-connector-mediastream-0.0.1.jar`） |

### ExtractAndCompressUDF（GPU 帧提取）

| 变量 | 默认 | 说明 |
|------|------|------|
| `NV_SAMPLE_STRATEGY` | `uniform_fps` | 抽帧策略：`uniform_fps` / `uniform_n` / `interval` / `keyframe` |
| `NV_SAMPLE_FPS` | `2.0` | `uniform_fps` 模式的目标 fps |
| `NV_SAMPLE_N` | `10` | `uniform_n` 模式的总帧数 |
| `NV_SAMPLE_INTERVAL_SEC` | `1.0` | `interval` 模式的间隔秒数 |
| `NV_TARGET_W` / `NV_TARGET_H` | `1280` / `720` | JPEG 输出最大边 |
| `NV_JPEG_Q` | `85` | JPEG 质量 1–100 |
| `NV_GPU_ID` | `0` | CUDA 设备号 |

### `frame_extract.patches` runtime 优化（默认全 OFF，等价 baseline）

| 变量 | 默认 | 说明 |
|------|------|------|
| `NV_PATCH_LOW_LATENCY` | `0` | NVDEC LOW-latency（跳 4 帧 reorder buffer，长尾收紧） |
| `NV_PATCH_CACHED_PARAMS` | `0` | `nvimgcodec.EncodeParams` LRU 缓存 |
| `NV_PATCH_SD_REUSE` | `0` | `SimpleDecoder` 跨 clip 复用 + SPS-VUI 预扫 + streaming fallback |
| `NV_PATCH_FAST_MP4` | `0` | 纯 Python MP4 atom parser 替换 PyAV `av.open()` |
| `NV_PATCH_SAFE_MODE` | `0` | 运行时 circuit-breaker（强制 streaming） |
| `NV_PATCH_KEYFRAME_ACCEL` | `0` | ⚠️ keyframe 极致快路径，但帧覆盖由上游 GOP 决定，可能极稀疏 |

推荐生产配置：`NV_PATCH_LOW_LATENCY=1 NV_PATCH_CACHED_PARAMS=1 NV_PATCH_SD_REUSE=1 NV_PATCH_FAST_MP4=1`，详见 [`python/frame_extract/README.md`](python/frame_extract/README.md)。

## `frame_extract` 子包

`python/frame_extract/` 是 GPU 帧提取/压缩的实现包，被 `ExtractAndCompressUDF` 直接使用。也可以独立 import 用于其他场景。

```
python/frame_extract/
├── __init__.py
├── README.md                 # patch flag 语义 + 性能数据 + 已知 SDK bug + 运维假设
├── common/                   # baseline 实现（无 patch 时的代码路径）
│   ├── extractor.py          # FrameExtractor — 主入口
│   ├── compressor.py         # CV-CUDA resize + nvImageCodec encode
│   ├── config.py             # ExtractionConfig
│   ├── sampling.py           # 抽帧策略
│   └── sps_vui.py            # H.264 SPS VUI 预扫工具（防 SimpleDecoder ctor SIGFPE）
├── patches/                  # 运行期可控的优化（默认全 OFF）
│   ├── _flags.py             # FLAGS dict + env var 加载
│   ├── _low_latency.py       # opt A: NVDEC LOW-latency
│   ├── _cached_params.py     # opt B: 缓存 EncodeParams
│   ├── _simpledecoder.py     # opt C: SimpleDecoder 跨 clip 复用
│   └── _fast_mp4_probe.py    # opt D: 纯 Python MP4 atom parser
└── tests/                    # mock-based 单测 + 真 GPU parity test
```

```python
from frame_extract.common import create_extractor
from frame_extract.common.config import ExtractionConfig

cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=2.0)
with create_extractor(cfg) as ex:
    for clip_bytes in incoming_clips:
        result = ex.process_bytes(clip_bytes)
```

`import frame_extract.patches` 即自动 install 所有 monkey patch（每个 patch 在 flag 关闭时是零成本透明 passthrough）。运行时也可以：

```python
import frame_extract.patches as patches
patches.enable_all()         # 等价于 LCSF 四项全开（不开 keyframe_acceleration）
patches.set_flag("safe_mode", True)  # 应急关掉 SD 复用
print(patches.get_routing_stats())   # SD vs streaming-fallback 路由计数
```

## 测试

```bash
cd python

# mock-based 单测（不需要 GPU / 样本视频，~30 个 test）
python -m pytest frame_extract/tests/test_patches.py -q
python -m pytest frame_extract/tests/test_compressor.py frame_extract/tests/test_config.py -q

# 真 GPU parity test（需要 NVIDIA GPU + 样本 MP4，自动 skip）
NV_PATCH_TEST_SAMPLES=/path/to/sample_video \
python -m pytest frame_extract/tests/test_patches_parity.py -q
```

完整测试套件 145 个 case，覆盖 16 种 flag 组合 × 多个真 sample 的 byte-identical JPEG 输出验证。

## 依赖

- Apache Flink 1.20 + PyFlink
- Python 3.10+
- NVIDIA GPU + CUDA
- `PyNvVideoCodec >= 2.1.0`（patches 中 SimpleDecoder 跨 clip 复用依赖此版本）
- `cvcuda`、`nvidia-nvimgcodec`、`torch`、`av`

connector JAR 需放入 `lib/` 目录。
