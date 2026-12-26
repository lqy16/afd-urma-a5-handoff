#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

export AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_SOURCE_ORDER=interleaved AFD_DG_MERGE_LIMIT=1 AFD_DG_FFN_PROFILE=0
cd "$(dirname "$0")" || exit 1
# shellcheck source=/dev/null
source ./env.sh || exit 1
set -euo pipefail
export OMP_NUM_THREADS=4 OMP_PROC_BIND=false PYTHONUNBUFFERED=1 TASK_QUEUE_ENABLE=0
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=1600
unset HCCL_OP_EXPANSION_MODE ASCEND_LAUNCH_BLOCKING
root=$(realpath "${FINE_BUILD:?use FINE_BUILD_OK path from build_fine.sh}")
export DG_JIT_CACHE_DIR="$root/cache"
run=$(mktemp -d "$PWD/build/events.XXXXXXXX")
echo "RUN_DIR=$run"
echo "FINE_BUILD=$root"
mkdir "$run/manifests"
cp "$root"/*.json "$run/manifests/"
for mode in ${FINE_MODES:-cp4 cp2 cp1}; do
    procs=8
    [[ "$mode" =~ ^cp[124]$ ]] || exit 2
    echo "START $mode"
    python3 -m torch.distributed.run --standalone --nproc-per-node="$procs" fine_run.py "$mode" "$run" "$root" "$@" 2>&1 | tee "$run/$mode.log"
    echo "DONE $mode"
done
python3 -m zipfile -c "$run/summary.zip" "$run"/??[1248]-*.json "$run/manifests"
echo "FINE_DONE $run"
