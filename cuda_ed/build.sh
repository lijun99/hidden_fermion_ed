#!/usr/bin/env bash
# Build the ed2d_gpu and ed2d_sym Python extensions (CUDA C++ + pybind11); MODULES="ed2d_sym" builds one.
# Usage: cuda_ed/build.sh [sm_arch, default 89] [output dir, default cuda_ed]
# Without the pybind11 Python module, set PYBIND11_INCLUDE to a copy of its include/ directory.
set -euo pipefail
ARCH=${1:-89}
OUT=$(realpath -m "${2:-$(dirname "$0")}")          # relative to the caller's directory
cd "$(dirname "$0")"
if python3 -c "import pybind11" 2>/dev/null; then
    INC=$(python3 -m pybind11 --includes)
else
    INC="-I${PYBIND11_INCLUDE:?pybind11 not importable; set PYBIND11_INCLUDE} -I$(python3 -c "import sysconfig; print(sysconfig.get_paths()['include'])")"
fi
EXT=$(python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
mkdir -p "$OUT"
for MOD in ${MODULES:-ed2d_gpu ed2d_sym}; do
    nvcc -O3 -std=c++17 -arch=sm_${ARCH} -shared -Xcompiler -fPIC,-O3 ${INC} ${MOD}.cu -o "$OUT/${MOD}${EXT}"
    echo "built $OUT/${MOD}${EXT}"
done
