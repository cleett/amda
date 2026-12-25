#!/bin/sh
set -eu
cd "$(dirname "$0")"
clang++ -x cuda --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_80 -O3 -S kernels.cu -o kernels.ptx
