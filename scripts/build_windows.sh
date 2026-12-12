#!/usr/bin/env bash
# ============================================================================
#  CYBERGHOST AI -- Windows (x86_64) plug-and-play build.
#  Cross-compiles a fully static cybergost-ai.exe with the mingw-w64
#  toolchain: no external DLLs, no runtime dependencies.
#
#  Usage:
#    bash scripts/build_windows.sh
#
#  NOTA (pt-PT): requer 'g++-mingw-w64-x86-64' (Ubuntu: sudo apt-get install
#  g++-mingw-w64-x86-64). Em Windows nativo o engine deteta cl.exe em runtime
#  (variable CG_CC pode forçar outro compilador para as mutacoes).
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

CXX="${CG_WIN_CXX:-x86_64-w64-mingw32-g++}"
OUT=build
mkdir -p "$OUT"

if ! command -v "$CXX" >/dev/null 2>&1; then
    echo "ERROR: $CXX not found. Install: sudo apt-get install g++-mingw-w64-x86-64" >&2
    exit 1
fi

FLAGS="-std=c++20 -O2 -Wall -Wextra -I."

SRCS=""
for d in kernel security_cybergost tensor_engine memory_engine evolution_compiler platform_win32; do
    for f in "$d"/*.cpp; do
        SRCS="$SRCS $f"
    done
done
SRCS="$SRCS ui/imgui_lite.cpp apps/cg_main.cpp"

# Static link: the exe must run on a clean Windows install with zero deps.
"$CXX" $FLAGS $SRCS -o "$OUT/cybergost-ai.exe" \
    -static -static-libgcc -static-libstdc++ -lpthread

echo "OK: $OUT/cybergost-ai.exe"
