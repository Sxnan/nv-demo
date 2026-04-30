#!/usr/bin/env bash
# build_wrapper_tgz.sh — 产出 nv-demo-wrapper-{gpu,cpu}.tar.gz（~2-3 MB gzip）。
# 内含 glibc 2.35 核心 so + 3 个 NSS 模块 + nsswitch.conf + run_python.sh。
# tar.gz 根目录下直接放 run_python.sh 和 compat/，不带父目录，保证 VVP 解压后
# <output_name>/run_python.sh 可用。
# 第 3 个参数指定 sibling env tar 名（决定内嵌 lib symlink 目标），CPU/GPU 各自构建。
#
# 选 tar.gz 而非 zip：tar 对 symlink 的语义原生、一致（libc.so.6 -> libc-2.35.so 这种
# 必须保留为 symlink，不能实体化成重复文件）；VVP / Flink `python.archives` 同时支持。
#
# Usage: build_wrapper_tgz.sh <output_tgz_path> [<glibc_staging_dir>] [<env_archive_name>]
#   output_tgz_path:     e.g. /root/yubo/nv-demo-wrapper.tar.gz   或 nv-demo-wrapper-cpu.tar.gz
#   glibc_staging_dir:   Phase 0 产物目录，默认 /root/yubo/glibc-2.35-staging/extracted
#   env_archive_name:    sibling env tar 文件名，决定 lib symlink 目标。
#                        默认 nv-demo-env-gpu.tar.gz (GPU)；CPU 版传 nv-demo-env-cpu.tar.gz
set -euo pipefail

OUT="${1:?Usage: $0 <output_tgz_path> [<glibc_staging_dir>] [<env_archive_name>]}"
STAGE="${2:-/root/yubo/glibc-2.35-staging/extracted}"
ENV_ARCHIVE="${3:-nv-demo-env-gpu.tar.gz}"
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"

[ -f "$SRC_DIR/run_python.sh" ]    || { echo "missing $SRC_DIR/run_python.sh"; exit 1; }

# 自适配 deb 布局：Ubuntu 20 及更早 deb 根下直接 /lib；Ubuntu 22+（usrmerge）根下是
# /usr/lib。两种都接受，自动探测。
if [ -d "$STAGE/lib/x86_64-linux-gnu" ]; then
  LIB_SRC="$STAGE/lib/x86_64-linux-gnu"
elif [ -d "$STAGE/usr/lib/x86_64-linux-gnu" ]; then
  LIB_SRC="$STAGE/usr/lib/x86_64-linux-gnu"
else
  echo "missing glibc lib dir under $STAGE (tried /lib and /usr/lib)"; exit 1
fi
echo "==> staging lib source: $LIB_SRC"

TMP=$(mktemp -d)
trap "rm -rf $TMP" EXIT

COMPAT="$TMP/compat/glibc-2.35"
mkdir -p "$COMPAT"

echo "==> copying glibc 2.35 core + loader (SONAME-only, 2.34+ 不再有 libc-X.Y.so)"
# glibc 2.34 合并了 libpthread/libdl/libresolv/librt/libnsl/libutil 进 libc.so.6；
# 这些 SONAME 文件仍然存在但多数是 empty stub（保留是为向后兼容 linker），仍然必须 copy。
# -a 保留 symlink；某些 SONAME 文件可能在不同 Ubuntu 版本下缺席（比如极简 libc6），
# 所以用 -e 判存才 copy。
for f in \
    ld-linux-x86-64.so.2 \
    libc.so.6 libm.so.6 libpthread.so.0 libdl.so.2 libresolv.so.2 \
    librt.so.1 libnsl.so.1 libutil.so.1 \
    libmvec.so.1 libanl.so.1 libBrokenLocale.so.1 libthread_db.so.1 ; do
  if [ -e "$LIB_SRC/$f" ]; then
    cp -a "$LIB_SRC/$f" "$COMPAT/"
  else
    echo "  skip (not present in this libc6 deb): $f"
  fi
done

echo "==> copying NSS modules (files/dns/compat)"
for f in libnss_files.so.2 libnss_dns.so.2 libnss_compat.so.2 ; do
  cp -a "$LIB_SRC/$f" "$COMPAT/"
done

echo "==> writing nsswitch.conf (minimal files+dns)"
cat > "$COMPAT/nsswitch.conf" <<NSSEOF
passwd:         files
group:          files
shadow:         files
hosts:          files dns
networks:       files
protocols:      files
services:       files
ethers:         files
rpc:            files
NSSEOF

echo "==> copying wrapper scripts"
cp "$SRC_DIR/run_python.sh"    "$TMP/run_python.sh"
chmod +x "$TMP/run_python.sh"

echo "==> creating bin/python{,3,3.11} symlinks to run_python.sh"
# flink_agents.runtime.env.PythonEnvironmentManager 假设 python.executable 路径
# 形如 .../bin/pythonX.Y，会做 substring(0, lastIndexOf("/bin/python") - 1) 取
# venv 根目录；如果路径里没有 "/bin/python" 就 StringIndexOutOfBoundsException。
# 在 wrapper tar 里放 bin/python3.11 symlink 指回 run_python.sh，并把 VVP
# python.executable 配置成 nv-demo-wrapper.tar.gz/bin/python3.11 即可满足
# flink_agents 的 path 模板；PyFlink 不 parse 路径、只 exec 它，不受影响。
#
# 同时补上 bin/python 和 bin/python3：兜底外部 spawn 短名字 "python3" 走 PATH，
# 配合 run_python.sh 的 PATH 前置避免落到宿主 /usr/bin/python3（conda-pack 占位符
# 没 relocate，import encodings 直接 fatal）。
mkdir -p "$TMP/bin"
ln -s ../run_python.sh "$TMP/bin/python3.11"
ln -s ../run_python.sh "$TMP/bin/python3"
ln -s ../run_python.sh "$TMP/bin/python"

echo "==> creating PYTHONHOME stdlib facade (lib -> ../${ENV_ARCHIVE}/lib)"
# 真正让 in-JVM pemja 嵌入式 Python 起来的关键 symlink。
#
# flink-agents 自己的 PythonEnvironmentManager（源码：
# /Users/steven/code/gitspace/flink-agents/runtime/src/main/java/org/apache/flink/agents/runtime/env/PythonEnvironmentManager.java
# 行 54-73）在检测到 python.executable 来自 archive 时，会算 PYTHONHOME =
# <PYTHON_WORKING_DIR>/<archive 顶层目录名> —— 即 PYTHONHOME 被设成 wrapper
# 解压目录（".../python-archives/nv-demo-wrapper.tar.gz/"），不是 env 解压目录。
#
# 然后通过 pemja PythonInterpreterConfig.setPythonHome(...) 传给 native init。
# pemja 的 MainInterpreter.initialize(pythonExec, pythonHome) 是 native JNI，
# 直接 dlopen libpython3.11 + Py_InitializeFromConfig，PyConfig.home = wrapper 目录。
# CPython 在 <PYTHONHOME>/lib/python3.11/ 找 stdlib，wrapper 目录里压根没 lib，
# CPython init_fs_encoding 走 fallback 推断 sys.executable → 落到宿主
# /usr/bin/python3（占位符 sys.prefix）→ ModuleNotFoundError: encodings → fatal。
#
# Wrapper 修不了：pemja 是 in-JVM dlopen，不是 sub-process，run_python.sh 的
# PYTHONHOME / PATH 等 export 影响不到 JVM 内嵌的 Python。
# PyFlink jar 改不了：在 image 里、走 system classloader。
# 只能在 wrapper 这个 PYTHONHOME 目录里"模拟" venv 布局：放一个 lib symlink
# 指向 sibling env tar 的真实 lib 目录，让 CPython 透过 facade 找到 stdlib。
#
# 路径解析（worker working dir = python-archives/）：
#   <wd>/nv-demo-wrapper*.tar.gz/lib  →(symlink)→  ../${ENV_ARCHIVE}/lib
#   即 <wd>/${ENV_ARCHIVE}/lib，这就是 env 真实的 lib 目录（含
#   lib/python3.11/encodings/、site-packages/ 等完整 stdlib）。
# CPU 与 GPU 各自打一份 wrapper（symlink 目标不同）；run_python.sh 自身已 glob
# 自适配 ENV_DIR，整套脚本源码无 GPU/CPU 区分。
ln -s "../${ENV_ARCHIVE}/lib" "$TMP/lib"

echo "==> packing tar.gz (symlinks preserved natively)"
rm -f "$OUT"
# -h 不跟随 symlink；--owner/--group 规范化所有权；tar 默认保留 symlink 为 symlink
( cd "$TMP" && tar czf "$OUT" --owner=0 --group=0 --numeric-owner run_python.sh bin/ lib compat/ )

echo ""
echo "=== wrapper tar.gz ready ==="
ls -lh "$OUT"
echo "--- tar contents (symlinks shown as 'l' prefix in mode) ---"
tar tzvf "$OUT" | head -35

echo "--- sanity: required entries ---"
# 先一次性读取 tar 目录（避免 pipefail + grep -q 早退 SIGPIPE 引起误判）
LIST=$(tar tzf "$OUT")
for entry in run_python.sh bin/python3.11 bin/python3 bin/python lib \
             compat/glibc-2.35/ld-linux-x86-64.so.2 \
             compat/glibc-2.35/libc.so.6 compat/glibc-2.35/libnss_files.so.2 \
             compat/glibc-2.35/nsswitch.conf; do
  if grep -qxF "$entry" <<<"$LIST"; then
    echo "  OK   $entry"
  else
    echo "  FAIL $entry  (missing from tar.gz)"
    exit 1
  fi
done

echo "--- sanity: symlinks preserved (NOT materialized as full files) ---"
# libc.so.6 与 ld-linux-x86-64.so.2 应该是 symlink 条目（mode 第一位 'l'）
# bin/python* 和顶层 lib 也都必须是 symlink（指向 ../run_python.sh 或 ../nv-demo-env-gpu.tar.gz/lib）
tar tzvf "$OUT" 2>/dev/null | grep -E '^l' | head -10 || true
echo ""
echo "=== done ==="
