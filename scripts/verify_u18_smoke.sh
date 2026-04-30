#!/usr/bin/env bash
# verify_u18_smoke.sh — Ubuntu 18.04 (glibc 2.27) 容器冒烟。模拟 VVP 多 archive
# sibling 布局：env tar 和 wrapper tar.gz 都解压到 Python worker cwd 作为兄弟目录。
#
# 证明：bundled glibc（当前 wrapper 里打包的版本，目标 2.35）在 Ubuntu 18 宿主上
# 能跑通 Python + torch + PyNvVideoCodec import 链，绕开 fcntl64@GLIBC_2.28 以及
# cryptography 等 Rust wheel 对更高 glibc 符号（GLIBC_2.33+）的需求。
#
# Usage: verify_u18_smoke.sh <env_source> <wrapper_tgz>
#   env_source:   env tar 路径（/path/to/nv-demo-env-gpu.tar.gz）或已解压的目录
#   wrapper_tgz:  /path/to/nv-demo-wrapper.tar.gz
set -euo pipefail

ENV_SRC="${1:?Usage: $0 <env_tar_or_dir> <wrapper_tgz>}"
WRAPPER_TGZ="${2:?Usage: $0 <env_tar_or_dir> <wrapper_tgz>}"
[ -f "$WRAPPER_TGZ" ] || { echo "missing wrapper: $WRAPPER_TGZ"; exit 1; }

# 构造 sibling 布局：目录名必须与 VVP 部署时归档文件名一致
STAGE=$(mktemp -d)
trap "rm -rf $STAGE" EXIT

echo "==> staging env at $STAGE/nv-demo-env-gpu.tar.gz/"
if [ -d "$ENV_SRC" ]; then
  # 目录：直接 bind mount（避免 cp 几 GB）
  # 用 symlink 方式让 STAGE 下出现同名目录
  ln -s "$(readlink -f "$ENV_SRC")" "$STAGE/nv-demo-env-gpu.tar.gz"
  BIND_EXTRA="-v $(readlink -f "$ENV_SRC"):$(readlink -f "$ENV_SRC"):ro"
else
  mkdir -p "$STAGE/nv-demo-env-gpu.tar.gz"
  tar xzf "$ENV_SRC" -C "$STAGE/nv-demo-env-gpu.tar.gz"
  BIND_EXTRA=""
fi

echo "==> staging wrapper at $STAGE/nv-demo-wrapper.tar.gz/"
mkdir -p "$STAGE/nv-demo-wrapper.tar.gz"
tar xzf "$WRAPPER_TGZ" -C "$STAGE/nv-demo-wrapper.tar.gz"
chmod +x "$STAGE/nv-demo-wrapper.tar.gz/run_python.sh"

echo "==> launching ubuntu:18.04 smoke container"
docker run --rm -i \
  -v "$STAGE":"$STAGE":ro \
  $BIND_EXTRA \
  -w "$STAGE" \
  ubuntu:18.04 \
  bash -s <<'SMOKE'
set -e
echo "=== host glibc ==="
ldd --version | head -1
echo "=== working dir layout ==="
ls -la "$PWD"
echo ""
echo "=== ldd python3.11 via bundled loader (核心证据: libc 指向 wrapper 的 compat/glibc-*) ==="
COMPAT="$(ls -d "$PWD/nv-demo-wrapper.tar.gz/compat/glibc-"*/ | head -n1)"
COMPAT="${COMPAT%/}"
ENV_DIR="$PWD/nv-demo-env-gpu.tar.gz"
"$COMPAT/ld-linux-x86-64.so.2" --library-path "$COMPAT:$ENV_DIR/lib" \
    --list "$ENV_DIR/bin/python3.11" 2>&1 | head -10
echo ""
echo "=== running wrapper ==="
"$PWD"/nv-demo-wrapper.tar.gz/run_python.sh -c '
import sys, socket
print("python:", sys.version.split()[0])
print("executable:", sys.executable)

# 核心 (必须通过，glibc 层证据)
import torch
print("torch:", torch.__version__, "cuda_available:", torch.cuda.is_available())
import av
print("av:", av.__version__)
from PIL import Image
print("PIL: loaded")
print("getaddrinfo(localhost):", socket.getaddrinfo("localhost", 80)[:1])

# GPU 相关（docker 无 GPU toolkit 时失败是预期的，记录 warning 不 fail）
for name in ["PyNvVideoCodec", "cvcuda"]:
    try:
        mod = __import__(name)
        print(f"{name}: loaded", getattr(mod, "__version__", "(no version)"))
    except Exception as e:
        msg = str(e)
        if "libnvidia" in msg or "libcuda" in msg or "cuda" in msg.lower():
            print(f"{name}: SKIP (expected in non-GPU docker - {type(e).__name__}: {msg[:80]})")
        else:
            print(f"{name}: FAIL (unexpected)", repr(e))
            raise
'
echo ""
echo "=== smoke OK (glibc 层 + CPU-side imports 全通；GPU 库 SKIP 是预期) ==="
SMOKE
