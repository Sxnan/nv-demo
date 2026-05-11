#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型管理工具 — 下载 HuggingFace 模型到本地或打包为压缩包

用法:
    # 1. 从 HuggingFace 下载模型到本地目录
    python scripts/model_tool.py download Qwen/Qwen2.5-1.5B-Instruct ./models/qwen2.5-1.5b

    # 2. 将本地模型目录打包为 tar.gz
    python scripts/model_tool.py pack ./models/qwen2.5-1.5b ./models/qwen2.5-1.5b.tar.gz

    # 3. 将本地模型目录打包为 zip
    python scripts/model_tool.py pack ./models/qwen2.5-1.5b ./models/qwen2.5-1.5b.zip

    # 4. 下载并一步打包
    python scripts/model_tool.py download Qwen/Qwen2.5-1.5B-Instruct ./models/qwen2.5-1.5b.tar.gz

    # 5. 查看压缩包内容
    python scripts/model_tool.py info ./models/qwen2.5-1.5b.tar.gz

环境:
    下载时需要网络访问 HuggingFace。
    设置 HF_ENDPOINT=https://hf-mirror.com 可使用国内镜像加速。
"""

from __future__ import annotations

import argparse
import os
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path


def download_model(model_id: str, output_path: str) -> str:
    """从 HuggingFace 下载模型到本地

    Args:
        model_id: HuggingFace 模型 ID，如 "Qwen/Qwen2.5-1.5B-Instruct"
        output_path: 输出路径（目录或压缩包路径）

    Returns:
        模型目录路径
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("错误: 需要安装 huggingface_hub。运行: pip install huggingface_hub")
        sys.exit(1)

    # 判断输出是目录还是压缩包
    is_archive = output_path.endswith(".tar.gz") or output_path.endswith(".tgz") or output_path.endswith(".zip")

    if is_archive:
        # 先下载到临时目录，再打包
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = snapshot_download(
                repo_id=model_id,
                local_dir=tmpdir,
                local_dir_use_symlinks=False,
            )
            print(f"模型已下载到: {model_dir}")
            _pack_model(model_dir, output_path)
            return model_dir
    else:
        # 直接下载到目标目录
        os.makedirs(output_path, exist_ok=True)
        model_dir = snapshot_download(
            repo_id=model_id,
            local_dir=output_path,
            local_dir_use_symlinks=False,
        )
        print(f"模型已下载到: {model_dir}")
        return model_dir


def pack_model(model_dir: str, output_path: str) -> None:
    """将本地模型目录打包为压缩包

    Args:
        model_dir: 模型目录路径
        output_path: 输出压缩包路径（.tar.gz / .tgz / .zip）
    """
    model_dir = os.path.expanduser(model_dir)
    output_path = os.path.expanduser(output_path)

    if not os.path.isdir(model_dir):
        print(f"错误: 模型目录不存在: {model_dir}")
        sys.exit(1)

    _pack_model(model_dir, output_path)


def _pack_model(model_dir: str, output_path: str) -> None:
    """内部打包函数"""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    if output_path.endswith(".tar.gz") or output_path.endswith(".tgz"):
        with tarfile.open(output_path, "w:gz") as tar:
            for item in Path(model_dir).iterdir():
                resolved = item.resolve()
                if resolved.is_file():
                    tar.add(str(resolved), arcname=item.name)
                elif resolved.is_dir():
                    tar.add(str(resolved), arcname=item.name, recursive=True)
        print(f"已打包为 tar.gz: {output_path}")

    elif output_path.endswith(".zip"):
        with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for item in Path(model_dir).iterdir():
                _zip_add_follow_symlinks(zf, item, item.name)
        print(f"已打包为 zip: {output_path}")

    else:
        print(f"错误: 不支持的输出格式: {output_path}。支持 .tar.gz / .tgz / .zip")
        sys.exit(1)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"压缩包大小: {size_mb:.1f} MB")


def _zip_add_follow_symlinks(zf: zipfile.ZipFile, path: Path, arcname: str) -> None:
    """递归添加文件到 zip，跟随符号链接"""
    resolved = path.resolve()
    if resolved.is_file():
        zf.write(str(resolved), arcname=arcname)
    elif resolved.is_dir():
        for child in resolved.iterdir():
            _zip_add_follow_symlinks(zf, child, f"{arcname}/{child.name}")


def info_model(path: str) -> None:
    """查看模型压缩包信息

    Args:
        path: 压缩包路径
    """
    path = os.path.expanduser(path)

    if not os.path.isfile(path):
        print(f"错误: 文件不存在: {path}")
        sys.exit(1)

    if path.endswith(".tar.gz") or path.endswith(".tgz"):
        with tarfile.open(path, "r:gz") as tar:
            members = tar.getmembers()
            print(f"压缩包: {path}")
            print(f"文件数: {len(members)}")
            print(f"内容:")
            for m in members[:20]:
                size_kb = m.size / 1024
                print(f"  {m.name} ({size_kb:.1f} KB)")
            if len(members) > 20:
                print(f"  ... 还有 {len(members) - 20} 个文件")

    elif path.endswith(".zip"):
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
            print(f"压缩包: {path}")
            print(f"文件数: {len(infos)}")
            print(f"内容:")
            for info in infos[:20]:
                size_kb = info.file_size / 1024
                print(f"  {info.filename} ({size_kb:.1f} KB)")
            if len(infos) > 20:
                print(f"  ... 还有 {len(infos) - 20} 个文件")

    else:
        print(f"错误: 不支持的文件格式: {path}")
        sys.exit(1)

    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"压缩包大小: {size_mb:.1f} MB")


def main():
    parser = argparse.ArgumentParser(
        description="模型管理工具 — 下载 HuggingFace 模型到本地或打包为压缩包",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # download
    dl_parser = subparsers.add_parser("download", help="从 HuggingFace 下载模型")
    dl_parser.add_argument("model_id", help="HuggingFace 模型 ID，如 Qwen/Qwen2.5-1.5B-Instruct")
    dl_parser.add_argument("output", help="输出路径（目录或 .tar.gz/.zip 压缩包）")

    # pack
    pack_parser = subparsers.add_parser("pack", help="将本地模型目录打包为压缩包")
    pack_parser.add_argument("model_dir", help="模型目录路径")
    pack_parser.add_argument("output", help="输出压缩包路径（.tar.gz/.tgz/.zip）")

    # info
    info_parser = subparsers.add_parser("info", help="查看模型压缩包信息")
    info_parser.add_argument("path", help="压缩包路径")

    args = parser.parse_args()

    if args.command == "download":
        download_model(args.model_id, args.output)
    elif args.command == "pack":
        pack_model(args.model_dir, args.output)
    elif args.command == "info":
        info_model(args.path)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
