#!/bin/bash
# VVP python.executable 入口 (Approach W)。
# 用 bundled glibc 启动 env 内 python3.11，绕过 Ubuntu 18 宿主 glibc 2.27 缺
# fcntl64@GLIBC_2.28 的问题，同时满足 env 里 Rust 编译的 wheel（如 cryptography）
# 对更高 glibc 符号（GLIBC_2.33+）的要求。env tar 字节级不改，wrapper 自带全部兼容层。
#
# 部署布局（由 VVP python.archives 多 archive 机制产生）：
#   $CWD/nv-demo-env-{v2,cpu,...}.tar.gz/   ← env tar 解压后（GPU 或 CPU 版本）
#   $CWD/nv-demo-wrapper{,-cpu,...}.tar.gz/ ← wrapper tar.gz 解压后
#     run_python.sh                 ← 本脚本
#     compat/glibc-*/               ← bundled glibc + NSS 模块（唯一子目录）
set -e

SELF="$(readlink -f "$0")"
WRAPPER_DIR="$(dirname "$SELF")"                         # .../nv-demo-wrapper*.tar.gz/
CWD="$(dirname "$WRAPPER_DIR")"                          # Python worker 的 working directory
# 自动定位 sibling env tar 解压目录：约定文件名形如 nv-demo-env*.tar.gz，
# VVP python.archives 同一作业里只挂一个 env tar，glob 匹配第一个即可。
# 这样 GPU (nv-demo-env-gpu.tar.gz) / CPU (nv-demo-env-cpu.tar.gz) 共用本脚本。
ENV_DIR="$(ls -d "$CWD"/nv-demo-env*.tar.gz/ 2>/dev/null | head -n1)"
ENV_DIR="${ENV_DIR%/}"
# 自动定位 compat/glibc-<ver>/ 目录：避免脚本和 wrapper 内的 glibc 版本硬编码脱节。
# 约定 wrapper 只包含单一 glibc 版本；若未来需多版本共存再扩展。
COMPAT="$(ls -d "$WRAPPER_DIR"/compat/glibc-*/ 2>/dev/null | head -n1)"
COMPAT="${COMPAT%/}"

if [ -z "$ENV_DIR" ] || [ ! -x "$ENV_DIR/bin/python3.11" ]; then
  echo "[run_python.sh] FATAL: env not found (glob $CWD/nv-demo-env*.tar.gz/)" >&2
  echo "[run_python.sh] check python.archives includes a nv-demo-env*.tar.gz archive" >&2
  ls -la "$CWD" >&2
  exit 97
fi
if [ -z "$COMPAT" ] || [ ! -x "$COMPAT/ld-linux-x86-64.so.2" ]; then
  echo "[run_python.sh] FATAL: bundled loader missing at $COMPAT" >&2
  echo "[run_python.sh] wrapper tar.gz may not have been built correctly" >&2
  ls -la "$WRAPPER_DIR/compat/" >&2 2>/dev/null || echo "[run_python.sh] $WRAPPER_DIR/compat does not exist" >&2
  exit 97
fi

# sys.executable 回指 wrapper，防 Flink runtime / 第三方库读 sys.executable 走偏
export PYTHONEXECUTABLE="$SELF"

# Python 标准库定位。conda-pack 打包的 env 里 python3.11 二进制把 stdlib 路径烘焙成
# 占位符（/home/task_.../_h_env_placehold_...），正常靠 conda-unpack 在解压后重写。
# VVP 的 python.archives 解压不会跑 conda-unpack，所以占位符还在；叠加上 ld-linux
# 显式启动破坏了 /proc/self/exe fallback 搜索 → Python 找不到 encodings 等 stdlib。
# 显式 PYTHONHOME 覆盖这一切，Python 直接从 $PYTHONHOME/lib/python3.11/ 加载 stdlib。
export PYTHONHOME="$ENV_DIR"

# 防 site-packages 污染 + 不读宿主用户 startup 脚本（VVP 镜像无关，但保险）
export PYTHONNOUSERSITE=1
unset PYTHONSTARTUP

# PATH 前置 wrapper bin：让任何 spawn `python3` / `python` 短名字（flink-agents
# Java 端 ProcessBuilder、LLM SDK helper、multiprocessing.spawn 兜底等）经 PATH
# 解析时，第一站命中 $WRAPPER_DIR/bin/python3 → ../run_python.sh，自动套上
# bundled glibc + PYTHONHOME 启动 env python，不会再落到宿主 /usr/bin/python3
# （那是 conda-build 的 system python，sys.prefix 全是 _h_env_placehold_... 占位符，
# import encodings 直接 fatal）。
#
# 注意不能把 $ENV_DIR/bin 也前置：env 里的 python3 是真实二进制，绕过 ld-linux
# 直接执行会被 Ubuntu 18 宿主 glibc 2.27 缺 fcntl64@GLIBC_2.28 等符号挡掉，
# 必须经 wrapper 套 ld-linux 才能跑。
export PATH="$WRAPPER_DIR/bin:${PATH:-/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin}"

# System-wide shim：wrapper 自己的 bin/ 只在"继承了本 run_python.sh 设置的 PATH"的进程里
# 有用；但很多 caller 不经过 wrapper（JVM 自己 spawn 的 Java 子进程、VVP/Gemini 等专有 jar
# 里的 native 调用、镜像 base 层的 init/probe 脚本等），它们看到的 PATH 没有 wrapper bin。
# 这些 caller 若用 short name `python3` 会沿默认 PATH 命中宿主 /usr/bin/python3
# （VVP 镜像的 conda-pack 占位符 Python，sys.prefix 是 _h_env_placehold_...，
# 任何 exec 它的进程都会 `ModuleNotFoundError: encodings` fatal 挂掉 → 带崩 TM）。
#
# 解法：往一个 **TM 默认 PATH 里早于 /usr/bin 的目录** 种 symlink 指到 wrapper bin。
# 日志里 TM 默认 PATH 是 .../bin:/flink/bin:.../bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:...
# `/flink/bin` 排第二位、flink 用户有写权限；`/usr/local/bin` 排第五、通常也可写。
# 这样任何 caller 走 PATH 查 `python3`，第一站命中我们种的 symlink →
# $WRAPPER_DIR/bin/python3.11 → ../run_python.sh → 自动套 bundled glibc + PYTHONHOME
# 启 env python，不会再落到宿主 conda-pack 占位符上。
#
# 幂等（ln -sf 重建同名即可）、非致命（目录不可写就跳过、不 exit）。
# 种进去之后，即便本次 run_python.sh 晚于某次 caller spawn，后续 attempt 重试时
# shim 已就位，Flink 的 failover (fixed-delay attempts=2147483647) 能接住。
# 注意：成功路径上**绝对不能**往 stdout / stderr 写任何东西。PyFlink JM 端会跑
# python -c '<probe>' 解析 pyflink-udf-runner.sh 路径，用 redirectErrorStream=true
# 把 stderr merge 进 stdout 读第一行 —— 任何我们这里的 echo 都会被当成路径，
# 序列化进 Environment.Process.command 下发到 TM，TM exec 那个多行字符串
# 直接 "No such file or directory"。以前诊断 echo 就是这么炸的。
for _shim_dir in /flink/bin /usr/local/bin /tmp/nv-demo-shim; do
  [ -d "$_shim_dir" ] || mkdir -p "$_shim_dir" 2>/dev/null || continue
  [ -w "$_shim_dir" ] || continue
  ln -sf "$WRAPPER_DIR/bin/python3.11" "$_shim_dir/python3"    2>/dev/null || continue
  ln -sf "$WRAPPER_DIR/bin/python3.11" "$_shim_dir/python"     2>/dev/null || true
  ln -sf "$WRAPPER_DIR/bin/python3.11" "$_shim_dir/python3.11" 2>/dev/null || true
  break
done
unset _shim_dir

# PYTHONPATH 前置 env site-packages：
# Flink Java 端启动 python 进程前会注入
#   PYTHONPATH=<work>/nv-demo-code:/flink/opt/python/pyflink.zip:...
# pyflink.zip 是 VVP 镜像里 bundled 的旧版（apache-flink 1.20.3 stock，没有 dataframe
# 子包，table.udf 也不接受 concurrency 等新 kwargs）。env-cpu 里我们注入了内部 patched
# pyflink + dataframe 子包，必须让它在 import 解析时早于 pyflink.zip，否则会出现：
#   - pyflink.dataframe 来自 env (新)
#   - pyflink.table.udf 来自 pyflink.zip (旧)
# 然后 dataframe.udf 调 table.udf(... concurrency=...) → TypeError。
# 在这里 prepend，hard 覆盖 Flink 注入的 PATH 顺序。
_ENV_SITE="$ENV_DIR/lib/python3.11/site-packages"
export PYTHONPATH="$_ENV_SITE:${PYTHONPATH:-}"

# LD_LIBRARY_PATH 双保险（主通路是下面的 --library-path）
export LD_LIBRARY_PATH="$COMPAT:$ENV_DIR/lib:/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

# 显式 loader + --library-path 覆盖 ELF 的 PT_INTERP 和 rpath 搜索：
#   $COMPAT                          — 优先，满足 env 里所有 ELF 对 2.28+ 符号的引用
#                                     （含 Rust 编译 wheel 的 GLIBC_2.33 等）
#   $ENV_DIR/lib                     — env 自带的 libstdc++/libgcc_s/libpython
#   /usr/lib/x86_64-linux-gnu        — 宿主 NVIDIA Container Toolkit 注入的 libcuda.so.1 等
exec "$COMPAT/ld-linux-x86-64.so.2" \
     --library-path "$COMPAT:$ENV_DIR/lib:/usr/lib/x86_64-linux-gnu" \
     "$ENV_DIR/bin/python3.11" "$@"
