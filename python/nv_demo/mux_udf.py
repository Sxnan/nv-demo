# -*- coding: utf-8 -*-
"""视频音频合轨UDF模块 — 基于 PyAV (FFmpeg) remux"""

import io
import time
from dataclasses import dataclass
from typing import Optional

import av
from pyflink.table import DataTypes
from pyflink.table.udf import udf


def _add_stream_compat(output_container, template_stream):
    """Add a stream from a template, compatible with PyAV 13+ and 17+."""
    try:
        return output_container.add_stream_from_template(template_stream)
    except AttributeError:
        return output_container.add_stream(template=template_stream)


@dataclass
class MuxConfig:
    """
    视频音频合轨配置

    可选参数:
        output_format: 输出容器格式，默认 mp4
        timing_log_path: 耗时日志输出路径
    """
    output_format: str = "mp4"
    timing_log_path: Optional[str] = None


def create_mux_video_audio_udf(config: Optional[MuxConfig] = None):
    """
    创建视频音频合轨UDF

    Args:
        config: 合轨配置对象，为None时使用默认配置

    Returns:
        配置好的UDF
    """
    if config is None:
        config = MuxConfig()

    from nv_demo.timing import log_timing as _log_timing

    @udf(result_type=DataTypes.BYTES())
    def mux_video_audio_udf(segment_id: str, video_bytes: bytes, audio_bytes: bytes) -> bytes:
        """
        将视频和音频合轨，输出合轨后的容器文件字节
        """
        if video_bytes is None or audio_bytes is None:
            return None

        t0 = time.perf_counter()
        try:
            # 1. 用内存文件打开输入
            video_in = av.open(io.BytesIO(video_bytes), mode="r")
            audio_in = av.open(io.BytesIO(audio_bytes), mode="r")

            # 2. 获取视频总时长 (单位：秒)
            in_v_stream = video_in.streams.video[0]
            if in_v_stream.duration:
                video_duration_sec = float(in_v_stream.duration * in_v_stream.time_base)
            else:
                video_duration_sec = float(video_in.duration / av.time_base)

            # 3. 输出也写到内存
            out_buf = io.BytesIO()
            output = av.open(out_buf, mode="w", format=config.output_format)

            # 4. 找到音频流并添加输出流
            in_a_stream = audio_in.streams.audio[0]
            out_v_stream = _add_stream_compat(output, in_v_stream)
            out_a_stream = _add_stream_compat(output, in_a_stream)

            # 5. 准备迭代器
            video_iter = video_in.demux(in_v_stream)
            audio_iter = audio_in.demux(in_a_stream)

            v_pkt = next(video_iter, None)
            a_pkt = next(audio_iter, None)

            # 6. 交织处理 Packets
            while v_pkt is not None or a_pkt is not None:
                v_time = float(v_pkt.dts * v_pkt.time_base) if (v_pkt is not None and v_pkt.dts is not None) else float("inf")
                a_time = float(a_pkt.dts * a_pkt.time_base) if (a_pkt is not None and a_pkt.dts is not None) else float("inf")

                if v_time <= a_time and v_pkt is not None:
                    if v_pkt.dts is not None:
                        v_pkt.stream = out_v_stream
                        output.mux(v_pkt)
                    v_pkt = next(video_iter, None)
                elif a_pkt is not None:
                    if a_time > video_duration_sec:
                        a_pkt = None
                    else:
                        if a_pkt.dts is not None:
                            a_pkt.stream = out_a_stream
                            output.mux(a_pkt)
                        a_pkt = next(audio_iter, None)
                else:
                    break

            # 7. 关闭资源
            video_in.close()
            audio_in.close()
            output.close()

            result = out_buf.getvalue()
            elapsed = time.perf_counter() - t0
            _log_timing(segment_id, "mux", elapsed, config.timing_log_path or "")
            return result

        except Exception as e:
            print(f"视频音频合轨失败: {e}")
            return None

    return mux_video_audio_udf
