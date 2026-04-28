# `frame_extract` — patches & operational notes

`ExtractAndCompressUDF` 的 GPU 帧提取/压缩实现包。

* [`common/`](./common/) — vanilla baseline 实现（与 origin `nv-delivery` 对齐）
* [`patches/`](./patches/) — 4 个可独立开关的 monkey patch
* [`tests/`](./tests/) — mock 单测 + 真 GPU parity test（共 145 case）

本 README 分两部分：

1. [Switchable runtime optimizations](#switchable-runtime-optimizations) —— `patches/` 子包的 API、flag、用法、性能数据
2. [Known issues & operational assumptions](#known-issues--operational-assumptions) —— 优化项的注意事项

---

## Switchable runtime optimizations

把 NVDEC LOW-latency、`EncodeParams` 缓存、`SimpleDecoder` 跨 clip 复用、纯 Python
MP4 atom parser 四类优化做成 **可独立开关** 的 monkey patch，作用在 `FrameExtractor` 上。下游消费者**不需要改 import**——只需
`import frame_extract.patches`，原版 `FrameExtractor.process_bytes(...)`
自动获得对应优化的行为。


### 四个开关（+ 两个 sub-flag）

| flag | 默认 | 替换的 module attribute | 说明 | 实现 |
|---|---|---|---|---|
| `low_latency` | OFF | `nvc.CreateDecoder` | 注入 `latency=DisplayDecodeLatencyType.LOW`，跳过 4 帧 display reorder buffer，平均 max 长尾收紧 | `_low_latency.py` |
| `cached_encode_params` | OFF | `nvimgcodec.EncodeParams` | 按 `(quality_type, quality_value)` lru_cache，省掉 retry 循环里反复 ctor 的几毫秒 | `_cached_params.py` |
| `simpledecoder_reuse` | OFF | `FrameExtractor.process_bytes` + `close` | `SimpleDecoder + reconfigure_decoder` 跨 clip 复用 NVDEC session（中位 ~1.5× 加速）+ SPS-VUI 预扫 + streaming fallback | `_simpledecoder.py` |
| `safe_mode` (sub-flag of #3) | OFF | （在上面 #3 内部分支） | 运行时 circuit-breaker：所有 clip 强制走 streaming 路径，不 touch SimpleDecoder | `_simpledecoder.py` |
| `keyframe_acceleration` (sub-flag of #3) | **OFF** ⚠️ | （在上面 #3 内部分支） | `strategy='keyframe'` 时是否走 SD fast path（9-20× 加速）。**默认 OFF**——开启时每 clip 输出帧数完全由上游 GOP 决定，可能极稀疏，详见下文 Known issues §2 | `_simpledecoder.py` |
| `fast_mp4_probe` | OFF | `extractor._get_metadata_from_bytes` | 纯 Python MP4 atom parser 替换 `av.open(BytesIO(...))`：~13 ms PyAV 探测 → ~15 µs，每 clip 节省 7-26 ms。失败则透明 fallback 到 PyAV | `_fast_mp4_probe.py` |

环境变量映射：`NV_PATCH_LOW_LATENCY` / `NV_PATCH_CACHED_PARAMS` / `NV_PATCH_SD_REUSE` / `NV_PATCH_SAFE_MODE` / `NV_PATCH_KEYFRAME_ACCEL` / `NV_PATCH_FAST_MP4`，值 `1` 即开启。

### 用法

```python
import frame_extract.patches as patches
from frame_extract.common import create_extractor   # 公共工厂入口
from frame_extract.common.config import ExtractionConfig

# 推荐生产配置（跨 clip session 复用 + 长尾收紧 + 快速 MP4 解析）
patches.apply(
    low_latency=True,
    cached_encode_params=True,
    simpledecoder_reuse=True,
    fast_mp4_probe=True,
)
# 简写（等价于上面 4 个全开）：
patches.enable_all()

# 用原版 API，patches 透明生效
cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=2.0)
with create_extractor(cfg) as ex:
    for clip in incoming_clips:
        ex.process_bytes(clip)   # 走 SimpleDecoder reuse 路径

# 运行时 circuit-breaker（不重启进程）
patches.set_flag("safe_mode", True)
# 之后所有 process_bytes 走原版 streaming 路径

# 监控 SimpleDecoder vs streaming fallback 路由比例
print(patches.get_routing_stats())
# {'sd': 9847, 'fallback': 12, 'keyframe_fallback': 0, 'total': 9859}

# 完全卸载，回到导入前状态
patches.revert()
```

#### 环境变量启动

```bash
NV_PATCH_LOW_LATENCY=1 \
NV_PATCH_CACHED_PARAMS=1 \
NV_PATCH_SD_REUSE=1 \
NV_PATCH_FAST_MP4=1 \
python -m nv_demo
```

只要 worker 进程 `import frame_extract.patches`（这个包导入即自动 `install()`），
上面的 env var 就会被 `_flags.py` 读取并生效。

#### 消融实验

```python
import frame_extract.patches as patches
from itertools import product

patches.install()  # 安装 patches，所有 flag 默认 OFF

for low_lat, cache, sd, fast_mp4 in product([False, True], repeat=4):
    patches.set_flag("low_latency", low_lat)
    patches.set_flag("cached_encode_params", cache)
    patches.set_flag("simpledecoder_reuse", sd)
    patches.set_flag("fast_mp4_probe", fast_mp4)
    # ... 跑你的 benchmark / 验证 ...

patches.revert()
```

### 文件结构

```
frame_extract/patches/
├── __init__.py        # apply() / revert() / set_flag() / get_routing_stats() / status()
│                      #   import 时自动 install() 所有 monkey patch
├── _flags.py          # FLAGS dict + env var loader
├── _low_latency.py    # opt A: wrap nvc.CreateDecoder
├── _cached_params.py  # opt B: wrap nvimgcodec.EncodeParams (lru_cache)
├── _simpledecoder.py  # opt C: replace FrameExtractor.process_bytes + close,
│                      #         use shared SPS-VUI helper from common.sps_vui
└── _fast_mp4_probe.py # opt D: pure-Python MP4 atom parser, ~870× faster
                       #         than PyAV; falls back transparently
```

### 开关组合的语义参考

| 配置 | 等价于 |
|---|---|
| `patches.revert()` | 完全无 patch，与 import 前状态相同 |
| 装载 patches，所有 flag OFF（默认） | 行为等同 vanilla：每个 patch 都是透明 passthrough |
| `patches.enable_all()` | 推荐生产配置：L+C+S+F，keyframe 仍 fallback 到 streaming |
| `patches.apply(safe_mode=True)`（开 SD 后） | 临时 circuit-breaker：所有 clip 跳过 SD 走 streaming |
| `patches.apply(simpledecoder_reuse=True, keyframe_acceleration=True)` | keyframe 优化，**注意稀疏帧风险** |


---

## Known issues & operational assumptions


### 1. ⚠️ PyNvVideoCodec `SimpleDecoder` SIGFPE on broken SPS VUI

#### 触发条件

H.264 SPS 的 **VUI timing 字段被 muxer / encoder 写错**——例如某些三方 muxer
把 `num_units_in_tick` 写成 `1` 而不是 `1001`，让 fps 字段被 NVDEC 解读成异常
的极大值（如 30000 fps）。NVDEC `SimpleDecoder` ctor 内部基于这个值算 surface
pool / decoder cache 大小，触发整数除零，**C++ 侧 `SIGFPE` 直接杀死 worker
进程**——`SIGFPE` 是 hardware-level 信号，**Python 抓不到**。

实际场景中绝大多数主流 muxer（FFmpeg `libavformat` / GPAC / MP4Box / Bento4
等）写出来的 SPS VUI 都是合法的；这个问题主要出现在：

* 部分老旧 / 小众 muxer（`L-SMASH` 某些版本、`MP4 Studio Multimedia Production
  Suite` 等）muxed 的 H.264 文件
* 视频上传 / 转码链路里被某个中间环节错误 remux 过的文件
* 第三方上传场景（用户自行制作的视频）

#### 当前的自动评估

`frame_extract.patches._simpledecoder` 在每个 clip 调用
`is_sps_vui_safe_for_simpledecoder(extradata, codec_name)`（见
`common/sps_vui.py`）做 ~1 ms 纯 Python avcC bit-parse，根据
`time_scale / (2 × num_units_in_tick)` 是否落在合理 fps 范围 `[1, 240]` 决定
路由：

* 安全 → SimpleDecoder 快路径
* 不安全 → streaming 路径（`CreateDemuxer + CreateDecoder`，对 SPS VUI 鲁棒）

路由统计：`patches.get_routing_stats()` 的 `fallback` 计数。

#### 规避方案

* `safe_mode=True` 是运行时 circuit-breaker：发现新的 broken pattern 时不需要
  重启 worker，直接 `patches.set_flag("safe_mode", True)` 让所有 clip 走
  streaming
* 上游接入方应尽量统一用 `ffmpeg -movflags +faststart` 或 `MP4Box -inter` 这类
  主流 muxer，避免出现异常 VUI 字段
* 如果生产中观察到 `fallback` 计数异常增高，可以保存 sample 做 SPS dump
  确认是否触发了同类问题，必要时给 `sps_vui.is_safe_for_simpledecoder` 加
  pattern


### 2. ⚠️ `strategy='keyframe'` 帧数取决于上游 GOP

#### 原理

`strategy='keyframe'` 下每个 clip 的输出帧数 = 该 clip 的 IDR (keyframe) 数量，
**上游 encoder 的 GOP 越长，输出越稀疏**：

* GOP=30（标准 broadcast / 自家转码）→ 每秒 ~1 keyframe，10 s clip 约 10 帧
* GOP=120（常见 streaming 转码）→ 每秒 ~0.25 keyframe，10 s clip 约 2-3 帧
* GOP=250（部分长 GOP 编码）→ 每 ~10 s clip 只 1-2 帧
* IDR-on-scene-change（自适应 GOP）→ 帧数完全不可预期

#### 慎用建议

如果生产环境的上游 GOP 较长 / 不可控 / 不可预期，**请不要用
`strategy='keyframe'`**——譬如字幕生成等需要稳定帧覆盖的下游任务，会因为帧太稀疏而效果退化。

替代方案：

* `strategy='uniform_fps'` — 显式指定采样 fps（如 `2.0`），帧覆盖与 GOP 解耦
* `strategy='uniform_n'` — 每个 clip 抽固定 N 帧
* `strategy='interval'` — 按时间间隔采样

`patches.keyframe_acceleration` flag 默认 OFF：即便选了
`strategy='keyframe'`，patches 也会自动 fallback 到 streaming（与 vanilla
同帧覆盖、同输出，路由计数走 `get_routing_stats()['keyframe_fallback']`）。
**只有在确认上游 GOP 满足下游需求之后**，才显式开
`keyframe_acceleration=True` 换 9-20× 加速；首次开启会 emit 一次性 WARNING，
提醒上游 GOP 假设需要复核。

### 3. tempfile 与 worker 异常退出

`simpledecoder_reuse` 模式会在 `/tmp/patches_extractor_*.mp4` 写一个 per-worker
tempfile（同一文件每个 clip 反复覆写）。`FrameExtractor.close()` 时 unlink。

如果 worker 是被 `kill -9` 强杀（OOM-killer / 容器异常），这个 tempfile 会留在
`/tmp` 里。对存储压力可忽略（单文件 ≤ 几 MB），但要注意：

* 容器内 `/tmp` 通常是 `tmpfs`，重启自动清空，无需关心
* 长期跑在裸机的 worker，建议加 systemd-tmpfiles 或 cron 定期清理
  `/tmp/patches_extractor_*.mp4`

### 4. `fast_mp4_probe` 优化的依赖条件（不是 bug）

> 这是 `fast_mp4_probe` (opt D) **加速 patch** 的工作前提说明，不是 issue。
> 不满足条件时会**自动 fallback 到 PyAV**，没有正确性风险。

#### 工作前提

`fast_mp4_probe` 用纯 Python 直接 walk MP4 atom tree，把 PyAV 的 ~13 ms
`av.open()` 替换成 ~15 µs 的 header 解析，加速 ~870×。这个加速依赖容器满足：

* **non-fragmented MP4**：frame timing 完整存放在
  `moov.trak.mdia.minf.stbl.stts`
* H.264 / HEVC / AV1：sample entry fourcc 是 `avc1` / `hvc1` / `av01`，能从
  `avcC` / `hvcC` / `av1C` box 拿到 extradata

#### 不满足时

| 容器形态 | 行为 |
|---|---|
| Fragmented MP4 (DASH / HLS-CMAF segments) — frame 数据散在 `moof.trun` | 解析器 raise → fallback PyAV |
| 多 `moov` box | 只走第一个 |
| 非 H.264/HEVC/AV1 sample entry | codec 字段返回 fourcc 字符串，extradata 为 None |
| MP4 header 损坏 | 解析器 raise → fallback PyAV |

任何解析失败都会被 patched `_get_metadata_from_bytes` **静默 catch 并 fallback
到原版 PyAV 实现**——逻辑等价于关掉这个 flag，**没有正确性风险**，只是这个
clip 失去 ~13 ms 的加速。

#### 如果上游开始用 fragmented MP4 / DASH

需要扩展 `_fast_mp4_probe.parse_mp4_metadata` 也走 `moof.trun` 累计 sample
count；或者直接保持 PyAV fallback（每 clip 多 ~13 ms）。生产可以加 patch
hit-rate 监控来观察上游容器格式变化。
