#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TTS 合成独立测试作业

构建独立的 PyFlink 批处理作业，仅测试"解说词文本 → 解说音频"阶段。
不依赖 job.py 的完整流水线（视频采集、帧描述、解说词生成等）。

流程:
    输入 (segment_id, commentary_script)
        → synthesize_audio_udf (vLLM精简 + 负反馈 + DashScope TTS)
        → 输出 ROW(audio_bytes, adjusted_text)
        → demo.py 端计算所有统计信息（字数、时长、累积数据）

输出:
    - 每段独立的 WAV 音频文件
    - 所有段合并后的 combined.wav
    - 终端输出：每段详情 + 累积数据 + 汇总统计（Markdown 格式）
    - output-dir/tts_report.md：完整测试报告（Markdown）

使用示例:
    # 不控制时长（纯 DashScope TTS）
    python scripts/tts_job_demo.py

    # 控制每段 10 秒，vLLM 精简文本 + 负反馈
    python scripts/tts_job_demo.py --target-duration 10 \
        --adjust-model Qwen/Qwen2.5-1.5B-Instruct \
        --adjust-style "激情解说"

    # Intel CPU 使用 vLLM CPU 模式
    python scripts/tts_job_demo.py --target-duration 10 \
        --adjust-backend vllm-cpu

    # 指定输入文件（每行: segment_id|commentary_script）
    python scripts/tts_job_demo.py --target-duration 10 \
        --input scripts/test_commentary.txt

    # 输出音频到目录
    python scripts/tts_job_demo.py --target-duration 10 \
        --output-dir output

推荐文本调整模型:
    - Qwen/Qwen2.5-0.5B-Instruct  (~0.5GB, 最快, 适合简单裁剪)
    - Qwen/Qwen2.5-1.5B-Instruct  (~1.5GB, 推荐, 中英文能力强) [默认]
    - Qwen/Qwen2.5-3B-Instruct    (~3GB, 能力更强但推理较慢)

获取完整支持模型列表:
    访问 https://huggingface.co/models?search=Qwen/Qwen2.5-*-Instruct

注意:
    - 首次运行会自动下载 LLM 模型，需要网络连接
    - 设置 HF_ENDPOINT=https://hf-mirror.com 可加速模型下载
    - 需要设置 BAILIAN_APIKEY 环境变量
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional

# 确保可以从 scripts/ 目录导入 nv_demo 包
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


def _load_timing_log(path: str) -> tuple[dict[str, dict[str, float]], dict[str, dict]]:
    """读取 timing JSONL 日志。

    Returns:
        (timing, errors) 两个字典:
        - timing: {segment_id: {stage: elapsed_s}}
        - errors: {segment_id: {error, original_text, adjusted_text, model, voice, request_id, ...}}
    """
    timing: dict[str, dict[str, float]] = {}
    errors: dict[str, dict] = {}
    if not os.path.exists(path):
        return timing, errors
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                sid = record.get("segment_id", "")
                stage = record.get("stage", "")
                elapsed = record.get("elapsed_s", 0.0)
                if sid not in timing:
                    timing[sid] = {}
                timing[sid][stage] = elapsed
                # tts_error 阶段记录中包含错误详情
                if stage == "tts_error" and "error" in record:
                    errors[sid] = {k: v for k, v in record.items()
                                   if k not in ("segment_id", "stage", "elapsed_s")}
            except (json.JSONDecodeError, KeyError):
                continue
    return timing, errors


# 默认测试数据：多段不同长度的比赛描述，中立无感情，用于验证负反馈时长控制和风格改写
_DEFAULT_TEST_DATA = [
    ("seg01", "比赛开始，主队开球，球传至中场。"),
    ("seg02", "比赛进行到第87分钟，场上比分2比1。主队前锋李明在中场接队友传球后带球推进，过掉两名防守球员，突入禁区后推射得分。全场观众起立。"),
    ("seg03", "客队断球后发动反击，三脚传递打穿主队防线。"),
    ("seg04", "上半场第32分钟，主队获得角球。中后卫张强头球攻门得分。"),
    ("seg05", "客队门将完成一次扑救。"),
    ("seg06", "比赛节奏较快，双方交替进攻。"),
    ("seg07", "第55分钟，客队获得任意球。主罚球员起脚射门，皮球绕过人墙入网。比分变为1比1。"),
    ("seg08", "裁判吹响中场休息哨声。"),
    ("seg09", "主队换人，用前锋换下老将。"),
    ("seg10", "终场哨响，比赛结束。"),
]

# 长文本测试数据：每段比赛描述较长，中立无感情，用于验证截断/拼接/carryover 机制和风格改写效果
_LONG_TEST_DATA = [
    ("seg01", "比赛正式开始。主队身穿红色球衣，从画面左侧向右进攻。开场三十秒，主队中场王磊在中圈附近长传，找到禁区前沿的前锋赵刚。赵刚胸部停球后转身，面对门将起脚抽射，皮球擦右侧立柱入网。主队1比0领先。现场球迷发出欢呼声。"),
    ("seg02", "客队组织反击。第12分钟，客队边锋陈飞在右路突破两名防守球员后下底传中，找到禁区内的中锋刘洋。刘洋在两名后卫包夹下头球攻门。主队门将飞身将球扑出底线。客队获得角球。"),
    ("seg03", "客队角球开出，飞向禁区前点。主队后卫解围不远，皮球落到禁区弧顶的客队中场孙浩脚下。孙浩不等球落地，直接起左脚凌空抽射，皮球直挂球门右上角。主队门将奋力扑救但未触到球。比分变为1比1。"),
    ("seg04", "上半场第35分钟，双方在中场展开拼抢，犯规次数增多。主裁判已出示两张黄牌，分别给主队后腰和客队中后卫。比赛节奏放缓，双方在寻找对方防线漏洞。主队主教练在场边指挥球员调整站位。"),
    ("seg05", "上半场补时阶段，主队右边后卫张磊在右路45度传中，越过客队后卫头顶，找到后点包抄的赵刚。赵刚在无人盯防情况下头球攻门，皮球擦横梁飞出底线。"),
    ("seg06", "下半场开始，双方做出换人调整。主队用速度型边锋替换左边前卫，客队用防守型中场换下前腰。下半场开场5分钟，主队新上场边锋在左路突破后内切射门，被客队门将接住。"),
    ("seg07", "第68分钟，主队前锋赵刚在禁区内被客队后卫放倒，主裁判判罚点球。客队球员向裁判抗议。经VAR回看，主裁判维持判罚。主队队长王磊主罚，将球推向球门左下角，客队门将判断对方向但未扑到。比分变为2比1。"),
    ("seg08", "客队开始压上进攻，后防线提到中场附近。第78分钟，客队替补前锋在禁区前沿接队友直塞后挑射破门。比分变为2比2。客队继续向主队防线施压。"),
    ("seg09", "比赛进入最后10分钟。主队换上中后卫加强防守。客队全线压上，中后卫也参与进攻。场上局势紧张。"),
    ("seg10", "伤停补时第3分钟，主队发动反击。门将大脚开出门球，经中场两脚传递后来到右边路。替补边锋带球突破后在底线附近倒三角回传，跟进的中场球员迎球射门得分。比分变为3比2。主裁判吹响终场哨声。"),
]

_TEST_SCENARIOS = {
    "default": _DEFAULT_TEST_DATA,
    "long": _LONG_TEST_DATA,
}


def _load_test_data(path: str) -> list[tuple[str, str]]:
    """从文件加载测试数据，每行格式: segment_id|commentary_script"""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("|", 1)
            if len(parts) == 2:
                data.append((parts[0].strip(), parts[1].strip()))
    return data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TTS 合成独立测试作业 - 解说词文本 → 解说音频"
    )
    parser.add_argument(
        "--input",
        default=None,
        help="输入文件路径，每行: segment_id|commentary_script（默认使用内置测试数据）",
    )
    parser.add_argument(
        "--scenario",
        default="default",
        choices=list(_TEST_SCENARIOS.keys()),
        help="测试场景: default=混合长度, long=全长按文本（默认: default）",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="音频输出目录，不指定则只打印统计信息",
    )
    parser.add_argument(
        "--tts-model",
        default="qwen3-tts-flash",
        help="DashScope TTS 模型 (默认: qwen3-tts-flash)",
    )
    parser.add_argument(
        "--tts-voice",
        default=None,
        help="DashScope TTS 音色（不指定时由 LLM 根据 --adjust-style 自动选择）",
    )
    parser.add_argument(
        "--target-duration",
        type=float,
        default=None,
        help="每段目标音频时长（秒），不指定则不控制时长",
    )
    parser.add_argument(
        "--adjust-model",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="文本调整用的 LLM 模型 (默认: Qwen/Qwen2.5-1.5B-Instruct)",
    )
    parser.add_argument(
        "--adjust-model-path",
        default=None,
        help="本地模型路径（目录或 .tar.gz/.zip 压缩包），指定后 --adjust-model 可省略",
    )
    parser.add_argument(
        "--no-text-adjust",
        action="store_true",
        help="禁用文本调整和负反馈机制，仅做 TTS + 音频截断/拼接",
    )
    parser.add_argument(
        "--adjust-style",
        default="",
        help="解说风格描述，传入 LLM 精简 prompt",
    )
    parser.add_argument(
        "--chars-per-second",
        type=float,
        default=3.5,
        help="初始字/秒估算值 (默认: 3.5)",
    )
    parser.add_argument(
        "--gpu-memory",
        type=float,
        default=0.4,
        help="vLLM GPU 显存占用比例 (默认: 0.4)",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=2048,
        help="vLLM 最大上下文长度 (默认: 2048)",
    )
    parser.add_argument(
        "--adjust-backend",
        default="auto",
        choices=["auto", "gpu", "vllm-cpu", "transformers-cpu"],
        help="推理后端选择 (默认: auto)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="DashScope API 密钥 (默认: BAILIAN_APIKEY 环境变量)",
    )
    parser.add_argument(
        "--carryover-limit",
        type=float,
        default=None,
        help="carryover 音频累积上限（秒），不指定则不限制",
    )
    args = parser.parse_args()

    # 加载测试数据
    if args.input:
        test_data = _load_test_data(args.input)
        if not test_data:
            print(f"错误: {args.input} 中没有找到有效的测试数据")
            return
        print(f"从 {args.input} 加载了 {len(test_data)} 段解说词")
    else:
        test_data = _TEST_SCENARIOS[args.scenario]
        print(f"使用内置测试数据 [{args.scenario}] ({len(test_data)} 段)")

    # 确保输出目录存在
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    # 打印配置摘要
    print("=" * 60)
    print("TTS 合成测试作业配置")
    print("=" * 60)
    print(f"TTS 模型: {args.tts_model}")
    print(f"TTS 音色: {args.tts_voice or '(由 LLM 自动选择)'}")
    if args.target_duration:
        print(f"目标时长: {args.target_duration}s/段")
        print(f"文本调整: {'关闭' if args.no_text_adjust else '开启'}")
        if not args.no_text_adjust:
            print(f"文本调整模型: {args.adjust_model}")
            print(f"文本调整风格: {args.adjust_style or '(无)'}")
            print(f"字/秒估算: {args.chars_per_second}")
            print(f"推理后端: {args.adjust_backend}")
    else:
        print("时长控制: 关闭")
    print(f"测试数据: {len(test_data)} 段")
    if args.output_dir:
        print(f"输出目录: {args.output_dir}")
    print("=" * 60)
    print()

    # ── 构建 PyFlink 作业（使用 DataFrame API） ────────────────────────────────

    import pyflink.dataframe as pf
    from nv_demo.tts_udf import TTSConfig, create_synthesize_row_udf

    # 增大 Python UDF 执行超时，避免 CPU 模式下 transformers 推理超时导致 gRPC 断开
    pf.config.set("python.fn-execution.timeout", "300s")

    # 环境信息
    import platform
    import torch
    import psutil
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    gpu_memory = None
    if cuda_available:
        try:
            gpu_memory = f"{torch.cuda.get_device_properties(0).total_mem / (1024**3):.1f} GB"
        except Exception:
            pass
    env_info = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": psutil.cpu_count(logical=True),
        "cpu_physical": psutil.cpu_count(logical=False),
        "memory_total": f"{psutil.virtual_memory().total / (1024**3):.1f} GB",
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_memory": gpu_memory,
        "torch_version": torch.__version__,
    }
    try:
        import vllm
        env_info["vllm_version"] = vllm.__version__
    except ImportError:
        env_info["vllm_version"] = "not installed"

    # 注册 TTS UDF
    api_key = args.api_key or os.getenv("BAILIAN_APIKEY")
    timing_log_path = os.path.join(args.output_dir, "timing.jsonl") if args.output_dir else None
    tts_config = TTSConfig(
        model=args.tts_model,
        voice=args.tts_voice,
        api_key=api_key,
        target_duration=args.target_duration,
        adjust_model=args.adjust_model,
        adjust_model_path=args.adjust_model_path,
        enable_text_adjust=not args.no_text_adjust,
        adjust_style=args.adjust_style,
        chars_per_second=args.chars_per_second,
        adjust_gpu_memory=args.gpu_memory,
        adjust_max_model_len=args.max_model_len,
        adjust_backend=args.adjust_backend,
        timing_log_path=timing_log_path,
    )
    synthesize_row_udf = create_synthesize_row_udf(tts_config)

    # 创建输入 DataFrame
    input_df = pf.from_records(test_data, schema=["segment_id", "commentary_script"])

    # 执行 TTS 合成
    result_df = input_df.with_column("r", synthesize_row_udf(
        pf.col("segment_id"), pf.col("commentary_script")
    ))

    # 收集结果
    print("开始执行 TTS 合成...")
    print()

    results = result_df.collect()

    # 收集所有段的数据，在 demo 端计算所有统计信息
    rows: list[dict] = []
    all_audio_bytes: list[bytes] = []
    cum_original_chars = 0
    cum_adjusted_chars = 0
    cum_original_duration = 0.0
    cum_output_duration = 0.0
    carryover_pcm: Optional[bytes] = None
    wav_params: Optional[tuple] = None  # (rate, channels, sampwidth)

    def _wav_duration(audio_bytes: bytes) -> float:
        """从 WAV 字节计算时长"""
        import wave as _wave, io as _io
        try:
            with _wave.open(_io.BytesIO(audio_bytes), "rb") as wf:
                rate = wf.getframerate()
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                data_bytes = len(audio_bytes) - 44
                return max(0.0, data_bytes / (rate * channels * sampwidth))
        except Exception:
            return 0.0

    for row in results:
        segment_id = row[0]
        original_text = row[1] or ""
        tts_row = row[2]  # ROW<audio_bytes, adjusted_text>
        # DataFrame API wraps ROW in nested structure: _values[0] = [audio, text]
        if tts_row and hasattr(tts_row, '_values') and tts_row._values:
            inner = tts_row._values[0]
            audio_bytes = inner[0] if inner else None
            adjusted_text = inner[1] if len(inner) > 1 else ""
        else:
            audio_bytes = None
            adjusted_text = ""

        original_chars = len(original_text)
        adjusted_chars = len(adjusted_text)

        # 从 audio_bytes 计算原始时长和输出时长
        original_duration = _wav_duration(audio_bytes) if audio_bytes else 0.0
        output_duration = original_duration

        # 模拟截断/拼接逻辑以计算 carryover 和输出时长
        if audio_bytes and args.target_duration:
            import wave as _wave, io as _io
            with _wave.open(_io.BytesIO(audio_bytes), "rb") as wf:
                rate = wf.getframerate()
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                wav_params = (rate, channels, sampwidth)

            working_audio = audio_bytes
            # 拼接 carryover
            if carryover_pcm and len(carryover_pcm) > 0:
                bps = rate * channels * sampwidth
                orig_pcm = audio_bytes[44:]
                combined_pcm = carryover_pcm + orig_pcm
                buf = _io.BytesIO()
                with _wave.open(buf, "wb") as wf_out:
                    wf_out.setnchannels(channels)
                    wf_out.setsampwidth(sampwidth)
                    wf_out.setframerate(rate)
                    wf_out.writeframes(combined_pcm)
                working_audio = buf.getvalue()
                carryover_pcm = None

            working_dur = _wav_duration(working_audio)
            if working_dur > args.target_duration:
                bps = rate * channels * sampwidth
                max_data = int(args.target_duration * bps)
                pcm = working_audio[44:]
                carryover_pcm = pcm[max_data:]
                output_duration = args.target_duration
            else:
                output_duration = working_dur

        # carryover 时长
        carryover_duration = 0.0
        if carryover_pcm and wav_params:
            r, c, s = wav_params
            carryover_duration = len(carryover_pcm) / (r * c * s)

        if audio_bytes:
            all_audio_bytes.append(audio_bytes)
            if args.output_dir:
                output_path = os.path.join(args.output_dir, f"{segment_id}.wav")
                with open(output_path, "wb") as f:
                    f.write(audio_bytes)

        cum_original_chars += original_chars
        cum_adjusted_chars += adjusted_chars
        cum_original_duration += original_duration
        cum_output_duration += output_duration

        rows.append({
            "segment_id": segment_id,
            "original_text": original_text,
            "adjusted_text": adjusted_text,
            "original_chars": original_chars,
            "adjusted_chars": adjusted_chars,
            "original_duration": original_duration,
            "output_duration": output_duration,
            "carryover_duration": carryover_duration,
            "cum_original": cum_original_chars,
            "cum_adjusted": cum_adjusted_chars,
            "cum_original_duration": cum_original_duration,
            "cum_output_duration": cum_output_duration,
            "tts_error": audio_bytes is None and bool(original_text),
        })

    # ── 合并音频 ──────────────────────────────────────────────────────────

    if all_audio_bytes and args.output_dir:
        import wave
        import io

        combined_path = os.path.join(args.output_dir, "combined.wav")
        # 读取第一段获取参数
        first_wf = wave.open(io.BytesIO(all_audio_bytes[0]), "rb")
        params = first_wf.getparams()
        first_wf.close()

        with wave.open(combined_path, "wb") as out_wf:
            out_wf.setparams(params)
            for audio in all_audio_bytes:
                wf = wave.open(io.BytesIO(audio), "rb")
                out_wf.writeframes(wf.readframes(wf.getnframes()))
                wf.close()
        print(f"合并音频已保存: {combined_path}")
        print()

    # ── 构建 Markdown 报告 ───────────────────────────────────────────────

    if not rows:
        print("没有成功的合成结果")
        return

    md_lines: list[str] = []

    def md(line: str = "") -> None:
        md_lines.append(line)

    # 标题与配置
    md("# TTS 合成测试报告")
    md()
    md("## 测试配置")
    md()
    md(f"- **TTS 模型**: {args.tts_model}")
    md(f"- **TTS 音色**: {args.tts_voice or '(由 LLM 自动选择)'}")
    if args.target_duration:
        md(f"- **目标时长**: {args.target_duration}s/段")
        md(f"- **文本调整**: {'关闭' if args.no_text_adjust else '开启'}")
        if not args.no_text_adjust:
            md(f"- **文本调整模型**: {args.adjust_model}")
            md(f"- **文本调整风格**: {args.adjust_style or '(无)'}")
            md(f"- **字/秒估算**: {args.chars_per_second}")
            md(f"- **推理后端**: {args.adjust_backend}")
    else:
        md("- **时长控制**: 关闭")
    md(f"- **测试数据**: {len(test_data)} 段")
    md()

    # 完整命令行参数（隐藏敏感信息）
    md("## 完整调用参数")
    md()
    md("```")
    _sanitized_args = []
    _sensitive_keys = {"api_key"}
    for key, val in vars(args).items():
        if key in _sensitive_keys:
            _sanitized_args.append(f"--{key} ****")
        elif isinstance(val, bool):
            if val:
                _sanitized_args.append(f"--{key}")
        elif val is not None and val != "":
            _sanitized_args.append(f"--{key} {val!r}")
    _cmd = "python scripts/tts_job_demo.py " + " \\\n    ".join(_sanitized_args)
    md(_cmd)
    md("```")
    md()
    md("## 运行环境")
    md()
    md(f"- **操作系统**: {env_info['os']}")
    md(f"- **Python**: {env_info['python']}")
    md(f"- **CPU**: {env_info['cpu']} ({env_info['cpu_physical']} 物理核 / {env_info['cpu_count']} 逻辑核)")
    md(f"- **内存**: {env_info['memory_total']}")
    md(f"- **CUDA 可用**: {'是' if env_info['cuda_available'] else '否'}")
    if env_info['gpu_name']:
        md(f"- **GPU**: {env_info['gpu_name']}")
    if env_info['gpu_memory']:
        md(f"- **GPU 显存**: {env_info['gpu_memory']}")
    md(f"- **PyTorch**: {env_info['torch_version']}")
    md(f"- **vLLM**: {env_info['vllm_version']}")
    md()

    # 每段详情表格
    md("## 每段合成详情")
    md()
    md("| 段号 | 原始文本 | 调整后文本 | 原始字数 | 调整后字数 | 原始时长(s) | 输出时长(s) | Carryover(s) | 目标时长(s) | 偏差(s) | 状态 |")
    md("|------|----------|------------|----------|------------|-------------|-------------|--------------|-------------|---------|------|")
    target_dur = args.target_duration or 0.0
    for r in rows:
        # 偏差基于原始TTS时长，不足目标时视为0
        deviation = max(0.0, r["original_duration"] - target_dur) if target_dur > 0 else 0.0
        status = "❌ TTS错误" if r.get("tts_error") else "✅"
        md(
            f"| {r['segment_id']} | {r['original_text']} | {r['adjusted_text']} "
            f"| {r['original_chars']} | {r['adjusted_chars']} "
            f"| {r['original_duration']:.2f} | {r['output_duration']:.2f} "
            f"| {r['carryover_duration']:.2f} | {target_dur:.2f} "
            f"| {deviation:+.2f} | {status} |"
        )

    md()

    # 累积数据表格
    md("## 累积数据（拟合分析）")
    md()
    md("| 段号 | 累积原始字数 | 累积调整后字数 | 原始时长(s) | 累积原始时长(s) | 累积期望时长(s) | Carryover(s) |")
    md("|------|-------------|---------------|-------------|----------------|----------------|--------------|")
    for i, r in enumerate(rows):
        expected_cum = target_dur * (i + 1) if target_dur > 0 else 0.0
        md(
            f"| {r['segment_id']} | {r['cum_original']} | {r['cum_adjusted']} "
            f"| {r['original_duration']:.2f} "
            f"| {r['cum_original_duration']:.2f} | {expected_cum:.2f} "
            f"| {r['carryover_duration']:.2f} |"
        )

    md()

    # 分步耗时统计 — 从 timing JSONL 日志读取
    timing_data, tts_errors = _load_timing_log(timing_log_path) if timing_log_path else ({}, {})
    segment_ids = [r["segment_id"] for r in rows]

    md("## 分步耗时统计")
    md()
    md("| 段号 | 文本调整(s) | TTS合成(s) | 音频处理(s) | 总耗时(s) |")
    md("|------|------------|-----------|------------|----------|")
    for sid in segment_ids:
        t = timing_data.get(sid, {})
        md(
            f"| {sid} | {t.get('tts_text_adjust', 0.0):.3f} | {t.get('tts_synthesize', 0.0):.3f} "
            f"| {t.get('tts_audio_process', 0.0):.3f} | {t.get('tts_total', 0.0):.3f} |"
        )
    md()

    # 分步耗时汇总
    sum_text_adjust = sum(timing_data.get(sid, {}).get("tts_text_adjust", 0.0) for sid in segment_ids)
    sum_tts = sum(timing_data.get(sid, {}).get("tts_synthesize", 0.0) for sid in segment_ids)
    sum_audio = sum(timing_data.get(sid, {}).get("tts_audio_process", 0.0) for sid in segment_ids)
    sum_total = sum(timing_data.get(sid, {}).get("tts_total", 0.0) for sid in segment_ids)
    avg_text_adjust = sum_text_adjust / len(segment_ids) if segment_ids else 0.0
    avg_tts = sum_tts / len(segment_ids) if segment_ids else 0.0
    avg_audio = sum_audio / len(segment_ids) if segment_ids else 0.0
    avg_total = sum_total / len(segment_ids) if segment_ids else 0.0

    md("### 分步耗时汇总")
    md()
    md("| 阶段 | 总耗时(s) | 平均(s) | 占比(%) |")
    md("|------|----------|--------|--------|")
    if sum_total > 0:
        md(f"| 文本调整 | {sum_text_adjust:.3f} | {avg_text_adjust:.3f} | {sum_text_adjust / sum_total * 100:.1f} |")
        md(f"| TTS合成 | {sum_tts:.3f} | {avg_tts:.3f} | {sum_tts / sum_total * 100:.1f} |")
        md(f"| 音频处理 | {sum_audio:.3f} | {avg_audio:.3f} | {sum_audio / sum_total * 100:.1f} |")
        md(f"| **总计** | **{sum_total:.3f}** | **{avg_total:.3f}** | **100.0** |")
    md()

    # TTS 错误详情
    if tts_errors:
        md("## TTS 合成错误详情")
        md()
        md(f"共 **{len(tts_errors)}** 段合成失败，TTS 返回空音频（音频为空字节，下游 mux 将跳过音轨合轨）。")
        md()
        md("| 段号 | 错误信息 | 音色 | 原文字数 | 精简后字数 | 精简后文本 |")
        md("|------|---------|------|---------|-----------|-----------|")
        for sid, err in tts_errors.items():
            err_msg = err.get("error", "")
            # 截断错误信息
            if len(err_msg) > 60:
                err_msg = err_msg[:57] + "..."
            adjusted = err.get("adjusted_text", "")
            if len(adjusted) > 40:
                adjusted = adjusted[:37] + "..."
            md(
                f"| {sid} | {err_msg} | {err.get('voice', '-')} "
                f"| {err.get('original_chars', '-')} | {err.get('adjusted_chars', '-')} "
                f"| {adjusted} |"
            )
        md()
        md("**请求参数详情:**")
        md()
        for sid, err in tts_errors.items():
            md(f"- **{sid}**: model=`{err.get('model', '-')}`, voice=`{err.get('voice', '-')}`, request_id=`{err.get('request_id', '-')}`")
        md()

    # 汇总统计
    total_segments = len(rows)
    success_segments = len(all_audio_bytes)
    total_original_chars = rows[-1]["cum_original"] if rows else 0
    total_adjusted_chars = rows[-1]["cum_adjusted"] if rows else 0
    total_original_duration = rows[-1]["cum_original_duration"] if rows else 0.0
    final_carryover = rows[-1]["carryover_duration"] if rows else 0.0
    total_expected_duration = target_dur * total_segments if target_dur > 0 else 0.0

    md("## 汇总统计")
    md()
    md(f"- **总段数**: {total_segments}")
    md(f"- **成功**: {success_segments}")
    md(f"- **失败**: {total_segments - success_segments}")
    md(f"- **总原始字数**: {total_original_chars}")
    md(f"- **总调整后字数**: {total_adjusted_chars}")
    md(f"- **总精简字数**: {total_original_chars - total_adjusted_chars}")
    if total_expected_duration > 0:
        md(f"- **总期望时长**: {total_expected_duration:.2f}s ({total_segments}段 × {target_dur:.1f}s)")
        md(f"- **总原始TTS时长**: {total_original_duration:.2f}s")
        md(f"- **最终 Carryover**: {final_carryover:.2f}s")
    if args.output_dir:
        md(f"- **音频输出目录**: {args.output_dir}")
    md()

    # ── 输出到终端和文件 ────────────────────────────────────────────────

    report_text = "\n".join(md_lines)

    # 打印到终端
    print(report_text)

    # 写入 Markdown 文件
    if args.output_dir:
        report_path = os.path.join(args.output_dir, "tts_report.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_text)
        print(f"报告已保存: {report_path}")


if __name__ == "__main__":
    main()
