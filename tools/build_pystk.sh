#!/usr/bin/env bash
# Builds the game with `race.draw` (tools/pystk-draw.patch): training skips drawing the picture nobody looks at.
# Linux, needs git, cmake, g++ and the OpenGL and EGL headers (libgl-dev, libegl-dev).
# Usage: tools/build_pystk.sh <folder>   then put <folder>/pystk-fast first in PYTHONPATH
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
PYTHON=${PYTHON:-$REPO/.venv/bin/python}
mkdir -p "$1" && cd "$1"
[ -d pystk-src ] || git clone -q --depth 1 -b v1.1.2 https://github.com/philkr/pystk.git pystk-src
cd pystk-src
grep -q '"draw"' pystk_cpp/binding.cpp || git apply "$REPO/tools/pystk-draw.patch"
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE="$PYTHON" -DPYSTK_VERSION=1.1.2 \
  -DCMAKE_CXX_FLAGS="${CXXFLAGS:-} -include cstdint -include cstdlib -include limits" -DCMAKE_C_FLAGS="${CFLAGS:-}" ${CMAKE_ARGS:-}
make -j"$(nproc)" pystk
cd ../.. && mkdir -p pystk-fast && cp pystk-src/pystk.cpython*.so pystk-fast/
ln -sfn "$("$PYTHON" -c 'import os, pystk_data; print(list(pystk_data.__path__)[0])')" pystk-fast/pystk_data
