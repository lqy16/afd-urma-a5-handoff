#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: bash tools/traces.sh [input-dir] [output-dir] [path-to-trace_processor_shell]
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
code="$root/lab/fine"
src=${1:-$root/reference/fine}
dst=${2:-$root/reports/traces}
mkdir -p "$dst/analysis"
python3 -B "$code/fine_report.py" "$src/metrics.zip" --out "$dst/analysis"
python3 -B "$code/fine_waits.py" "$src/level3.npz.xz" --out "$dst/analysis"
python3 -B "$code/fine_urma.py" "$src/level3.npz.xz" --out "$dst/analysis"
for level in 3 4;do
    python3 -B "$code/fine_trace.py" "$src/level$level.npz.xz" --out "$dst/L$level"
done
if [[ -n ${3:-} ]];then
    python3 -B "$code/verify_fine.py" "$dst/L3" "$dst/L4" --tp "$3"
fi
