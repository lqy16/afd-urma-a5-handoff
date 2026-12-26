#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

set -euo pipefail
export AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_SOURCE_ORDER=interleaved AFD_DG_MERGE_LIMIT=1 AFD_DG_FFN_PROFILE=0
cd "$(dirname "$0")"
mkdir -p build
target=$(mktemp -d "$PWD/build/fine.XXXXXXXX")
echo "FINE_BUILD=$target"
python3 -B fine_inject.py "$target"
cp fine_compile.py "$target/"
cd "$target"
set +u
# shellcheck source=/dev/null
source ./env.sh
set -u
export DG_JIT_CACHE_DIR="$target/cache" OMP_NUM_THREADS=2
mkdir -p "$DG_JIT_CACHE_DIR"
python3 setup.py build_ext --inplace --force
printf '%s\n' cp4 cp2 cp1 | xargs -n1 -P2 python3 -B -u fine_compile.py
test "$(find "$DG_JIT_CACHE_DIR" -name kernel.o | wc -l)" -eq 27
echo "FINE_BUILD_OK $target"
