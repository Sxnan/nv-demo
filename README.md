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

## 当前仓库

当前仓库还是一个 POC 骨架，后续会逐步补齐 source、视频预处理、解说生成、TTS 和音视频合成链路。

```bash
uv sync
uv run python main.py
```
