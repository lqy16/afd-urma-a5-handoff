#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
python3 -B prepare.py verify
src=$root/sources/four/csrc/npu/deep_gemm
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
for cap in 4096 32768;do
    cp -R "$src/afd_deep_gemm/include" "$tmp/inc$cap"
    sed -i "s/kCapacity = 4096;/kCapacity = $cap;/" "$tmp/inc$cap/deep_gemm/layout/async_capacity.hpp"
    for test in check_input_shards check_four; do
        g++ -std=c++20 -O2 -I"$tmp/inc$cap" "$src/$test.cpp" -o "$tmp/$test"
        "$tmp/$test" |grep "=$cap "
    done
done
