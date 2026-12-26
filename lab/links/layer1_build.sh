#!/bin/bash
set -eo pipefail
base=$(cd "$(dirname "$0")" && pwd -P)
src="$base/fan3-2"
dest="$base/fan3-3"
mkdir "$dest"
cp -a "$src"/{aicpu,build_return.sh,env.sh,afd_deep_gemm} "$dest/"
cd "$dest"
python3 -B - <<'PY'
from pathlib import Path
p=Path('aicpu/ccu.cpp')
s=p.read_text()
for bef,aft in [('HcclRankGraphGetLinks(comm,0,rank,other','HcclRankGraphGetLinks(comm,1,rank,other'),('unsigned(other),unsigned(0),fp','unsigned(other),unsigned(1),fp')]:
    assert s.count(bef)==1
    s=s.replace(bef,aft)
p.write_text(s)
PY
if ! bash build_return.sh > ccu.log 2>&1;then tail -30 ccu.log;exit 1;fi
echo 'CCU_LAYER1_BUILT'
mkdir -p build/jit
