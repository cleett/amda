#!/bin/bash
# Regenerate embedded objects offline with LLVM clang/lld for gfx1201. No device libraries.
set -euo pipefail
cd "$(dirname "$0")"
for source in *.c; do
    tmp=$(mktemp -d)
    clang -target amdgcn-amd-amdhsa -mcpu=gfx1201 -mcode-object-version=5 -nogpulib \
        -O3 -Wall -Werror -ffp-contract=fast -c "$source" -o "$tmp/kernel.o"
    ld.lld -shared --build-id=none "$tmp/kernel.o" -o "${source%.c}.hsaco"
    unlink "$tmp/kernel.o"
    rmdir "$tmp"
done
