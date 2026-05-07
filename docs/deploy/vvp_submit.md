# VVP 部署 nv-demo 使用文档

VVP 作业跑起来依赖 OSS 上的 3 个 artifact。本文只讲怎么产出这 3 个包；VVP 表单字段、运行参数、环境变量、`python.executable` / `python.archives` / Slot Sharing Group + GPU 资源等所有运行时配置见示例作业：

> https://flink-cn-beijing.data.aliyun.com/web/a2278d04b3514b/zh/#/workspaces/a2278d04b3514b/namespaces/test-resouce-default/operations/stream/821df308-62ce-468c-a008-254b4a565b10/configuration

## 前置条件：构建机 SSH 私钥

本文命令通过 SSH 私钥连接构建机 `8.218.167.204`，下面所有 `ssh -i $YUBO_SSH_KEY` / `scp -i $YUBO_SSH_KEY` 都依赖 `YUBO_SSH_KEY` 环境变量指向你本地的 key。如需获取 key，联系 @予博。

```bash
export YUBO_SSH_KEY=~/.ssh/yubo.pem   # 或你实际放置 key 的路径
chmod 600 "$YUBO_SSH_KEY"             # 首次设置时执行一次
```

后续示例若直接复制粘贴，请确保当前 shell 已 `export` 了该变量；否则会得到 `Permission denied (publickey)`。

## Artifact 一览

env tar + wrapper tar **必须配对**（wrapper 内 `lib` symlink 目标硬编码 sibling env tar 名）：

| Artifact | 大小 | 变更频率 | 何时重打 |
|---|---|---|---|
| `nv-demo-env-gpu.tar.gz`（GPU） | ~4.4 GB | 低 | 仅 `python/pyproject.toml` 实际增/删/升级 Python 包时 |
| `nv-demo-wrapper-gpu.tar.gz`（GPU） | ~2.2 MB | 低 | 仅升级 bundled glibc / 改 `scripts/run_python.sh` 时 |
| `nv-demo-env-cpu.tar.gz`（CPU） | ~653 MB | 低 | `python/pyproject.toml` 增删 CPU 直接依赖时；**或新加包依赖 `pyflink.dataframe`、`flink_agents` 等内部子包时** |
| `nv-demo-wrapper-cpu.tar.gz`（CPU） | ~2.2 MB | 低 | 同 GPU wrapper |
| `nv-demo-code.zip` | ~14 MB | **高** | 每次 PyFlink 作业代码改动 |

> **配对约束**：wrapper 的 `lib` symlink 硬编码 sibling env tar 名（CPU wrapper → `../nv-demo-env-cpu.tar.gz/lib`，GPU wrapper → `../nv-demo-env-gpu.tar.gz/lib`），错配会让 pemja 嵌入式 Python init 找不到 stdlib。`run_python.sh` 自身已 glob `$CWD/nv-demo-env*.tar.gz/` 自适配 ENV_DIR，所以两个 wrapper 共用同一份脚本源码，区别只在 `lib` symlink 目标。
>
> **GPU vs CPU 选择**：
> - GPU 作业：`python.archives = nv-demo-env-gpu.tar.gz + nv-demo-wrapper-gpu.tar.gz`，`python.executable = nv-demo-wrapper-gpu.tar.gz/bin/python3.11`，VVP 表单声明 `gpu.A10` external resource，`NV_FRAME_BACKEND` 不设（默认 `gpu`）。
> - CPU 作业：`python.archives = nv-demo-env-cpu.tar.gz + nv-demo-wrapper-cpu.tar.gz`，`python.executable = nv-demo-wrapper-cpu.tar.gz/bin/python3.11`，**不**声明 `gpu.A10`，`containerized.{master,taskmanager}.env.NV_FRAME_BACKEND=cpu`。job.py 已自动跳过 `gpu-extract` slot sharing group。
>
> **CPU 模式必须配 wrapper**：env 里的 `cryptography 47.0.0` wheel 需要 glibc ≥ 2.33，而 VVP 镜像 (vvr-11.6.0) 的宿主 glibc 不够；wrapper 带的 bundled glibc 2.35 兜底。直接 `python.executable=nv-demo-env-cpu.tar.gz/bin/python3.11` 启动会 `ImportError: GLIBC_2.33 not found`。

## 1. nv-demo-env-gpu.tar.gz（GPU，构建机 conda-pack，~30 min）

构建机：`root@8.218.167.204:/root/yubo/nv-demo-env/`（持久化 conda env，~7.8 GB，apache-flink + flink-agents + `pyflink.dataframe` 内部子包 + PyNvVideoCodec + nvidia-nvimgcodec-cu12 + cvcuda-cu12 + torch + av + pillow + dashscope + requests + 依赖闭包）。

> ⚠️ **同 §1B 的 `pyflink.dataframe` 注入约束** —— GPU env 也必须注入，apache-flink 1.20.3 PyPI wheel 不带这个内部子包。每次 conda-pack 前先：
>
> ```bash
> cp -a /root/common/.venv/lib/python3.11/site-packages/pyflink/dataframe \
>       /root/yubo/nv-demo-env/lib/python3.11/site-packages/pyflink/
> ```

```bash
ssh -i $YUBO_SSH_KEY root@8.218.167.204

# (可选) 增/删/升级包
/root/yubo/nv-demo-env/bin/pip install <package>

# 注入内部 pyflink.dataframe
cp -a /root/common/.venv/lib/python3.11/site-packages/pyflink/dataframe \
      /root/yubo/nv-demo-env/lib/python3.11/site-packages/pyflink/

# conda-pack（直接输出最终文件名，scp 不再 rename）
/root/yubo/nv-demo-env/bin/conda-pack \
  -p /root/yubo/nv-demo-env \
  -o /root/yubo/nv-demo-env-gpu.tar.gz \
  --ignore-missing-files --force
exit

# scp 回本地（项目根）
scp -i $YUBO_SSH_KEY \
  root@8.218.167.204:/root/yubo/nv-demo-env-gpu.tar.gz \
  ./nv-demo-env-gpu.tar.gz
```

- `--ignore-missing-files` **必须加**：pip 装包会覆盖 conda 管理的部分 egg-info 元数据，conda-pack 严格模式会 fail。这些元数据文件不影响运行。
- env tar 字节级稳定：wrapper / code 改动**不动它**。
- 4.4 GB 从阿里云 ECS scp 回本地约 18-20 分钟，覆盖上传 OSS 同样要走一段。

### ⚠️ pyflink 必须**整树**注入（dataframe + table/udf.py + ...）

`pyflink.dataframe.udf.decorator` 调用 `pyflink.table.udf(... concurrency=...)`，但 PyPI `apache-flink 1.20.3` 自带的 `pyflink/table/udf.py` **不接受 concurrency** kwarg。`/root/common/.venv` 里其实有一整套 patched pyflink（dataframe **+ table/udf.py + ...** ），同时缺一不可，否则会报：

```
TypeError: udf() got an unexpected keyword argument 'concurrency'
```

且 VVP 镜像里 `/flink/opt/python/pyflink.zip` 早于 env 的 site-packages 在 PYTHONPATH 中，会"先抢到" `pyflink.table.udf` import，从而绕过 env 里的 patched 版本。`scripts/run_python.sh` 里已经 prepend `$ENV_DIR/lib/python3.11/site-packages` 到 PYTHONPATH 前面解决这个问题（commit `defeb1b` 起）。如果改 wrapper 时不小心把这段去掉，会"局部 import 不一致"再次出错。

### 仅注入 patched pyflink 的快速更新（避免 4.4 GB / 650 MB 重传）

如果 env 主体没有变，只想给本地 `nv-demo-env-{gpu,cpu}.tar.gz` 加 patched pyflink：

```bash
# 0. 拉 patched pyflink 全套（dataframe + table/udf.py 等）
mkdir -p /tmp/pyflink-patches
scp -i $YUBO_SSH_KEY -r \
    root@8.218.167.204:/root/common/.venv/lib/python3.11/site-packages/pyflink/dataframe \
    /tmp/pyflink-patches/
scp -i $YUBO_SSH_KEY \
    root@8.218.167.204:/root/common/.venv/lib/python3.11/site-packages/pyflink/table/udf.py \
    /tmp/pyflink-patches/table_udf.py

# 1. 安装 pigz 加速并行 gzip（macOS）
brew install pigz

# 2. 本地解包（~45s）
WORK=/tmp/nv-demo-env-gpu-inject
rm -rf "$WORK" && mkdir -p "$WORK"
pigz -dc nv-demo-env-gpu.tar.gz | tar -xf - -C "$WORK"

# 3. 注入：dataframe 子包 + 替换 table/udf.py（缺一不可）
DST="$WORK/lib/python3.11/site-packages/pyflink/"
rm -rf "$DST/dataframe"
cp -a /tmp/pyflink-patches/dataframe "$DST/"
cp /tmp/pyflink-patches/table_udf.py "$DST/table/udf.py"

# 4. 重压（~2 min，pigz 多核）
tar -cf - -C "$WORK" . | pigz > nv-demo-env-gpu.tar.gz.new

# 5. 校验 + 原子替换
pigz -dc nv-demo-env-gpu.tar.gz.new | tar -t 2>/dev/null | grep -q "pyflink/dataframe/__init__.py" \
    && mv nv-demo-env-gpu.tar.gz nv-demo-env-gpu.tar.gz.bak \
    && mv nv-demo-env-gpu.tar.gz.new nv-demo-env-gpu.tar.gz \
    && rm -rf "$WORK" /tmp/pyflink-df

# 总耗时 ~3 分钟（vs 服务器重打 + scp 50 分钟）
```

## 1B. nv-demo-env-cpu.tar.gz（CPU，构建机 conda-pack，~1 min）

构建机：`root@8.218.167.204:/root/yubo/nv-demo-env-cpu/`（持久化 conda env，~2 GB 解压 / 653 MB tar，apache-flink + flink-agents + `pyflink.dataframe` 内部子包 + av + pillow + dashscope + requests + 依赖闭包，**不含** torch / PyNvVideoCodec / cvcuda / nvidia-*-cu12 / CUDA runtime）。

耗时：首次 conda create + pip install 约 3-4 min（PyPI 拉 wheel 为主）；之后 conda-pack 30-60s。GPU 包动辄 30 min 是因为 nvidia-*-cu12 + torch 那一坨 4 GB wheel 占了绝大部分时间，CPU 包没有这些。

适用于 `NV_FRAME_BACKEND=cpu` 作业：CPU 走 PyAV 解码 + Pillow resize/JPEG，commentary / TTS / mux 与 GPU 路径完全一致。

> ⚠️ **patched pyflink 整树注入步骤**（master 切换到 DataFrame API 后必需）：
> apache-flink 1.20.3 PyPI wheel **不含** `pyflink.dataframe`（这是阿里内部的 600 KB 扩展子包），且 `pyflink/table/udf.py` 也是 patched 版本（接受 `concurrency` / `batch_size` / `num_gpus` 等新 kwargs）。构建机的 `/root/common/.venv` 里有完整版本，每次 conda-pack 前必须**两个都注入**：
>
> ```bash
> SRC=/root/common/.venv/lib/python3.11/site-packages/pyflink
> DST=/root/yubo/nv-demo-env-cpu/lib/python3.11/site-packages/pyflink
> rm -rf "$DST/dataframe" && cp -a "$SRC/dataframe" "$DST/"
> cp "$SRC/table/udf.py" "$DST/table/udf.py"
> ```
>
> 验证（仅检查 `pyflink.dataframe` 已注入）：
>
> ```bash
> /root/yubo/nv-demo-env-cpu/bin/python3.11 -c "import pyflink.dataframe; print('OK')"
> ```
>
> 如果还想验 patched `table/udf.py` 接受新 kwargs（`concurrency` 等），用 heredoc：
>
> ```bash
> /root/yubo/nv-demo-env-cpu/bin/python3.11 <<'PY'
> import pyflink.dataframe as pf
> @pf.udf(return_dtype=pf.DataType.string(), concurrency=1)
> def f(x): return x
> print('OK')
> PY
> ```
>
> **额外：`scripts/run_python.sh` 必须 prepend `$ENV_DIR/lib/python3.11/site-packages` 到 PYTHONPATH** —— VVP 镜像 `/flink/opt/python/pyflink.zip` 早于 env，会先 import 旧 `pyflink.table.udf`，导致 `dataframe.udf → table.udf(concurrency=...) → TypeError`。如果未来内部把 dataframe 子包发到 PyPI 且 image 自带 patched table/udf，可删除此步骤。

首次创建（已就位则跳过）：

```bash
ssh -i $YUBO_SSH_KEY root@8.218.167.204

/root/yubo/miniconda3/bin/conda create -y -p /root/yubo/nv-demo-env-cpu python=3.11
/root/yubo/nv-demo-env-cpu/bin/pip install conda-pack
/root/yubo/nv-demo-env-cpu/bin/pip install \
    "apache-flink==1.20.3" \
    "flink-agents==0.2.1" \
    "av>=16.1,<18" \
    "pillow>=12.2.0" \
    "dashscope>=1.24.6" \
    "requests>=2.28.0" \
    "setuptools<81"

# 注入内部 pyflink.dataframe（见上方警告）
cp -a /root/common/.venv/lib/python3.11/site-packages/pyflink/dataframe \
      /root/yubo/nv-demo-env-cpu/lib/python3.11/site-packages/pyflink/
```

打包 + scp：

```bash
# (可选) 增/删/升级包
/root/yubo/nv-demo-env-cpu/bin/pip install <package>

# 重要：增删包后如果触发了 pyflink overwrite，需要重新注入 dataframe
cp -a /root/common/.venv/lib/python3.11/site-packages/pyflink/dataframe \
      /root/yubo/nv-demo-env-cpu/lib/python3.11/site-packages/pyflink/

# conda-pack
/root/yubo/nv-demo-env-cpu/bin/conda-pack \
  -p /root/yubo/nv-demo-env-cpu \
  -o /root/yubo/nv-demo-env-cpu.tar.gz \
  --ignore-missing-files --force
exit

# scp 回本地（项目根）
scp -i $YUBO_SSH_KEY \
  root@8.218.167.204:/root/yubo/nv-demo-env-cpu.tar.gz \
  ./nv-demo-env-cpu.tar.gz
```

- 直接依赖与 `python/pyproject.toml` 同步，**砍掉 GPU 独占的 4 个**：`torch`、`PyNvVideoCodec`、`cvcuda-cu12`、`nvidia-nvimgcodec-cu12`（连带它们拖进来的 `nvidia-*-cu12` CUDA runtime 整体清空）。
- 传递依赖足够：`flink-agents` 自动带 `openai`（commentary 用），`pillow` / `av` 带 `numpy`。
- env tar ~653 MB，scp 回本地约 1-2 分钟，覆盖上传 OSS 也快得多。
- 与 GPU env tar 字节级独立，互不影响。
- **`av>=16.1`** 是 mov_text 软字幕路径所需（PyAV 16+ 才暴露 `SubtitleCodecContext.subtitle_header`）。burn-in 路径在 PyAV 13+ 都能跑，`mux_udf.py` 已加 `try/except AttributeError` 防御，env tar 里实际是 `av==17.0.1`。

## 2. nv-demo-code.zip（本地打包，秒级）

**最常重打的 artifact**：每次 `python/` 下源码改动都要重新生成并覆盖上传 OSS（JM 读的是 zip，不是源码目录）。

从 **`python/` 目录内**打包成 **flat 布局**（VVP 解压后直接是 `nv_demo/`、`frame_extract/` 等模块根，不带 `python/` 前缀）：

```bash
cd python && zip -r ../nv-demo-code.zip \
  nv_demo frame_extract examples pyproject.toml \
  -x "*/__pycache__/*" -x "*.pyc" -x "*.pyo" -x "*/.DS_Store" \
  -x "frame_extract/tests/*" -x "nv_demo/tests/*" \
  -x ".venv*/*" -x "demo_assets/*"
```

- **必须 `cd python` 再 zip**：直接从项目根 `zip -r python/...` 会带 `python/` 前缀，VVP 起作业时找不到 `nv_demo` 模块。
- 排除 `frame_extract/tests/`：里面有服务器回归 case（~4.5 GB 视频），不排会把 zip 撑爆。
- 当前产出 ~14 MB（其中 16 MB 字体 `nv_demo/assets/fonts/NotoSansSC-Regular.otf` 是字幕烧录用，必须包含；不算字体本体 zip ~330 KB）。
- 字幕开关 `NV_SUBTITLE_ENABLED=0` 时字体没用，但仍会被 zip 进去，体积影响很小，不必单独剥。

## 3. nv-demo-wrapper{,-cpu}.tar.gz（构建机脚本产出，~1 min）

**所有作业都要配 wrapper**：bundled glibc 2.35 兜底新 wheel 对 glibc ≥ 2.33 的依赖（`cryptography 47.0.0` 等）；同时充当 pemja 嵌入式 Python init 的 PYTHONHOME stdlib facade（`lib` symlink）。

CPU 与 GPU 各打一份 wrapper，区别仅在内部 `lib` symlink 目标：GPU wrapper 指 `../nv-demo-env-gpu.tar.gz/lib`，CPU wrapper 指 `../nv-demo-env-cpu.tar.gz/lib`。`run_python.sh` 自身已 glob `$CWD/nv-demo-env*.tar.gz/` 自适配 ENV_DIR，无 GPU/CPU 分支。

构建机一次性备料 Ubuntu 22.04 libc6（glibc 2.35），产物压在 `/root/yubo/glibc-2.35-staging/`，已就位无需重做：

```bash
# 一次性，已做过的话跳过
ssh -i $YUBO_SSH_KEY root@8.218.167.204
mkdir -p /root/yubo/glibc-2.35-staging && cd /root/yubo/glibc-2.35-staging
wget http://archive.ubuntu.com/ubuntu/pool/main/g/glibc/libc6_2.35-0ubuntu3.13_amd64.deb
ar x libc6_*.deb && mkdir extracted
tar --use-compress-program=unzstd -xf data.tar.zst -C extracted
exit
```

打包 + scp 回本地（脚本第 3 个参数选 env tar 名，决定 `lib` symlink 目标；不传默认 `nv-demo-env-gpu.tar.gz`）：

```bash
# 构建机 /root/yubo/scripts/ 下保留与本地 scripts/ 同步的 build_wrapper_tgz.sh + run_python.sh
# 改完后用 md5sum 对比一致即可直接构建。第 3 个参数指定 sibling env tar 名，
# 决定 wrapper 内 lib symlink 目标。

# GPU wrapper
ssh -i $YUBO_SSH_KEY root@8.218.167.204 \
  'bash /root/yubo/scripts/build_wrapper_tgz.sh \
     /root/yubo/nv-demo-wrapper-gpu.tar.gz \
     /root/yubo/glibc-2.35-staging/extracted \
     nv-demo-env-gpu.tar.gz'

# CPU wrapper
ssh -i $YUBO_SSH_KEY root@8.218.167.204 \
  'bash /root/yubo/scripts/build_wrapper_tgz.sh \
     /root/yubo/nv-demo-wrapper-cpu.tar.gz \
     /root/yubo/glibc-2.35-staging/extracted \
     nv-demo-env-cpu.tar.gz'

scp -i $YUBO_SSH_KEY \
  root@8.218.167.204:/root/yubo/nv-demo-wrapper-gpu.tar.gz \
  ./nv-demo-wrapper-gpu.tar.gz
scp -i $YUBO_SSH_KEY \
  root@8.218.167.204:/root/yubo/nv-demo-wrapper-cpu.tar.gz \
  ./nv-demo-wrapper-cpu.tar.gz
```

- bundled glibc 版本可升级：`scripts/build_wrapper_tgz.sh` 头部改一处版本号，`scripts/run_python.sh` 已自动探测 `compat/glibc-*/`。
- wrapper 内 `lib` symlink 必需（用于 pemja 嵌入式 Python 启动时定位 stdlib，不可省略）。
- 两个 wrapper 共用 `run_python.sh`（glob 找 sibling env tar），所以脚本本体改动只需重打两个 wrapper 任意一个时同步。

## 参数配置

VVP 表单字段、`python.executable` / `python.archives` 取值、运行参数（`containerized.master.env.*` / `containerized.taskmanager.env.*`）、所有环境变量、Slot Sharing Group + `gpu.A10` 资源声明，统一参考示例作业。

### CPU vs GPU 配置差异

- `python.archives` 同时换 env 与 wrapper：
  GPU `nv-demo-env-gpu.tar.gz + nv-demo-wrapper-gpu.tar.gz`
  CPU `nv-demo-env-cpu.tar.gz + nv-demo-wrapper-cpu.tar.gz`
- `python.executable` 也跟随：GPU 用 `nv-demo-wrapper-gpu.tar.gz/bin/python3.11`，CPU 用 `nv-demo-wrapper-cpu.tar.gz/bin/python3.11`
- `containerized.master.env.NV_FRAME_BACKEND=cpu` + `containerized.taskmanager.env.NV_FRAME_BACKEND=cpu`
- 表单**不需要**声明 `gpu.A10` external resource（job.py 已自动跳过 `gpu-extract` slot sharing group，map 与上游 source chain 在默认 slot group）

### 环境变量速查（job.py 实际读取）

| Env | 默认 | 说明 |
|---|---|---|
| `NV_FRAME_BACKEND` | `gpu` | `cpu` / `gpu`；CPU 走 PyAV+Pillow，GPU 走 PyNvVideoCodec+CV-CUDA |
| `NV_FRAME_GPU_ID` | `-1` | GPU 模式才有意义 |
| `NV_FRAME_SAMPLE_FPS` | `2.0` | 抽帧密度（uniform_fps 策略） |
| `NV_CLIP_DURATION` | `10 s` | HLS 源切段时长 |
| `NV_SOURCE_URL` | （必填） | 上游 HLS m3u8 URL |
| `NV_SINK_URL` | （必填） | 下游 RTMP URL |
| `NV_LLM_API_KEY` | （必填） | commentary 阶段 LLM 调用 |
| `BAILIAN_APIKEY` | （必填） | TTS 调用（dashscope） |
| **`NV_SUBTITLE_ENABLED`** | **`0`** | **`1` 启用字幕**：TTS 切到 CosyVoice 拉字级时间戳，mux 增加 cues 列与字幕处理 |
| `NV_SUBTITLE_BURN_IN` | `1` | 字幕开启时默认 burn-in（像素叠加，RTMP 链路必需）；置 `0` 走 mov_text 软字幕（仅 mp4 sink 看得到，RTMP/FLV 链路会丢） |
| `NV_TTS_MODEL` | 字幕开 → `cosyvoice-v3-flash`；字幕关 → `qwen3-tts-flash` | TTS 模型 |
| `NV_TTS_VOICE` | 字幕开 → `longxiaochun_v2`；字幕关 → `Peter` | 音色 |
| `NV_TTS_INSTRUCTION` | 空 | 仅 CosyVoice 用，情感/方言指令 |
| `NV_TIMING_LOG_PATH` | `output/timing_log.jsonl` | 各 stage 耗时 JSONL |
| `NV_COMMENTARY_LOG_PATH` | `output/commentary_log.jsonl` | commentary 文本 JSONL |
| `NV_CONNECTOR_JAR` | 自动探测 | mediastream connector JAR 路径 |

### 启用字幕需要补的 env

在原有 GPU/CPU 配置基础上，要打开字幕只需新增：

```
containerized.master.env.NV_SUBTITLE_ENABLED        1
containerized.taskmanager.env.NV_SUBTITLE_ENABLED   1
```

其它字幕相关参数（`NV_TTS_MODEL` / `NV_TTS_VOICE` / `NV_SUBTITLE_BURN_IN`）默认值就是 RTMP 烧录场景的最佳配置，不必显式设置。

参考：

> https://flink-cn-beijing.data.aliyun.com/web/a2278d04b3514b/zh/#/workspaces/a2278d04b3514b/namespaces/test-resouce-default/operations/stream/821df308-62ce-468c-a008-254b4a565b10/configuration
