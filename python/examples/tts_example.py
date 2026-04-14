# -*- coding: utf-8 -*-
"""
TTS语音合成Flink作业示例

本示例演示如何在PyFlink作业中使用千问TTS进行语音合成。

## 功能说明

该Flink作业从source表中读取待合成的文本，调用千问TTS API生成语音，
并将音频字节数据写入sink表。

## 使用方式

1. 安装依赖:
   ```bash
   cd /path/to/nv-demo/python
   uv sync
   ```

2. 设置API Key环境变量:
   ```bash
   export BAILIAN_APIKEY="你的百炼API密钥"
   ```

   或者在代码中直接指定:
   ```python
   tts_config = TTSConfig(
       api_key="sk-xxx",  # 直接指定API Key
       ...
   )
   ```

3. 运行示例:
   ```bash
   cd /path/to/nv-demo/python
   uv run python -m examples.tts_example
   ```

## 自定义配置

可以通过修改 `TTSConfig` 参数来调整TTS行为:

**必填参数**:
- `model`: TTS模型名称
- `voice`: 音色（如 Peter, Cherry 等）

**可选参数**:
- `api_key`: 百炼API密钥（默认从BAILIAN_APIKEY环境变量读取）
- `base_url`: API服务地址（默认北京地域）
- `language_type`: 语言类型（建议与文本语种一致，不指定则自动检测）
- `instructions`: 指令控制（需配合 qwen3-tts-instruct-flash 模型）
- `download_timeout`: 音频下载超时时间（默认30秒）

## 数据流

┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  text_source    │ ──► │ synthesize_audio │ ──► │   save_audio    │ ──► │  audio_sink     │
│  (text: STRING) │     │     (TTS UDF)    │     │   (保存文件)    │     │  (print输出)    │
└─────────────────┘     └──────────────────┘     └─────────────────┘     └─────────────────┘

## 输出文件

音频文件保存在当前工作目录下的 `output/` 文件夹中，文件名格式为 `{id}.wav`。
"""

import os
import sys

# 确保模块可以被正确导入
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyflink.datastream import StreamExecutionEnvironment
from pyflink.table import DataTypes, StreamTableEnvironment
from pyflink.table.expressions import col
from pyflink.table.udf import udf

from operators.tts_udf import TTSConfig, create_synthesize_audio_udf

# ── UDF: 保存音频文件 ────────────────────────────────────────────────────────

OUTPUT_DIR = "output"


@udf(result_type=DataTypes.STRING())
def save_audio_udf(audio_bytes: bytes, audio_id: str) -> str:
    """
    将音频字节数据保存到本地文件

    Args:
        audio_bytes: 音频字节数据
        audio_id: 音频ID，用于生成文件名

    Returns:
        保存的文件路径
    """
    if audio_bytes is None:
        return None

    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 生成文件路径
    file_path = os.path.join(OUTPUT_DIR, f"{audio_id}.wav")

    # 写入文件
    with open(file_path, "wb") as f:
        f.write(audio_bytes)

    return file_path


def main() -> None:
    # 创建Flink执行环境
    env = StreamExecutionEnvironment.get_execution_environment()
    t_env = StreamTableEnvironment.create(env)

    # ── TTS Configuration ─────────────────────────────────────────────────────

    tts_config = TTSConfig(
        model="qwen3-tts-flash",
        voice="Peter",
        api_key=os.getenv("BAILIAN_APIKEY"),  # 或直接指定: "sk-xxx"
        language_type="Chinese",
    )
    synthesize_audio_udf = create_synthesize_audio_udf(tts_config)

    # ── Source: 待合成的文本 ──────────────────────────────────────────────────

    # 使用VALUES语法创建测试数据
    # 实际使用时可替换为kafka、filesystem等连接器
    source_table = t_env.from_elements(
        [
            ("1", "今天我来给您说一段相声。相声讲究四门功课，说学逗唱。说不容易，嘴里要利索。大舌头说不了相声。"),
        ],
        schema=["id", "text"]
    )
    t_env.create_temporary_view("text_source", source_table)

    # ── Sink: 合成的音频 ──────────────────────────────────────────────────────

    # 使用print连接器输出结果（仅用于演示）
    # 实际使用时可替换为filesystem、kafka等连接器
    t_env.execute_sql("""
        CREATE TABLE audio_sink (
            id STRING,
            text STRING,
            file_path STRING
        ) WITH (
            'connector' = 'print'
        )
    """)

    # ── TTS处理流程 ───────────────────────────────────────────────────────────

    result = (
        t_env.from_path("text_source")
        # 合成语音
        .add_columns(synthesize_audio_udf(col("text")).alias("audio_bytes"))
        # 保存音频文件
        .add_columns(save_audio_udf(col("audio_bytes"), col("id")).alias("file_path"))
        .select(
            col("id"),
            col("text"),
            col("file_path")
        )
    )

    # 写入sink
    result.execute_insert("audio_sink").wait()

    print(f"TTS作业执行完成，音频文件保存在 {OUTPUT_DIR}/ 目录下")


if __name__ == "__main__":
    main()
