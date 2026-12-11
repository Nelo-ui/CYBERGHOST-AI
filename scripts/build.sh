#!/usr/bin/env bash
# ============================================================================
#  CYBERGHOST AI -- scripts/build.sh
#  Plug-and-play Linux build: one command, zero dependencies beyond g++ and
#  libc. Builds the sovereign host and runs the full test suite.
#
#  Usage:
#    bash scripts/build.sh          # build + test
#    bash scripts/build.sh --fast   # build only
# ============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT"

echo "== CYBERGHOST AI -- Linux build"
if ! command -v g++ >/dev/null 2>&1; then
    echo "FATAL: g++ not found (pt-PT: instalar com 'apt install build-essential')" >&2
    exit 1
fi

make -j"$(nproc 2>/dev/null || echo 2)"

if [ "${1:-}" != "--fast" ]; then
    make test
fi

echo ""
echo "== Plug and play: o binario esta em ./build/cg_main"
echo "   CG_STATE_DIR=./cg_state ./build/cg_main status"
echo "   CG_STATE_DIR=./cg_state ./build/cg_main        # REPL interativo"
