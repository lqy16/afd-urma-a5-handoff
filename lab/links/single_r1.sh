#!/bin/bash
set -eo pipefail
base=$(cd "$(dirname "$0")" && pwd -P)
cd "$base/single-1"
source ./env.sh
set -u
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONSAFEPATH=1 OMP_NUM_THREADS=2 OMP_PROC_BIND=false TASK_QUEUE_ENABLE=0 HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=1600 AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_SOURCE_ORDER=interleaved AFD_DG_FFN_PROFILE=0 DG_JIT_CACHE_DIR="$PWD/build/jit"
unset HCCL_OP_EXPANSION_MODE ASCEND_LAUNCH_BLOCKING
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
cat > one_bench.py <<'PY'
"""One initiator, one peer, no other network traffic during device events."""
import gc, importlib, json, os, statistics, sys, time
from datetime import timedelta
from pathlib import Path
import numpy as np
import torch, torch_npu, torch.distributed as dist

layer=int(os.environ["SINGLE_CCU_LAYER"])
assert layer in (0,1)
M=1<<20
sizes=(M,5406720,16*M,43253760,60*M,86507520,120*M,240*M)
methods=('AW','CR','AR','CW')
sync=torch.npu.synchronize
run=Path(sys.argv[1])
rank=int(os.environ['LOCAL_RANK'])
def log(*args):
    print(*args, flush=True)
def work(buf,store):
    ep=buf.endpoint
    service=buf.return_service
    stream=service.streams[0]
    pause=importlib.import_module('deep_gemm._C').npu_sleep
    mem=ep.fan_mem().view(3,256*M)
    seq=0
    def fence():
        nonlocal seq
        seq+=1
        k=f'ab{seq}'
        if store.add(k,1)==4: store.set(k+'x','y')
        else: store.wait([k+'x'],timedelta(seconds=300))
    rng=np.random.default_rng(9231)
    pattern=torch.from_numpy(rng.integers(-127,127,size=(3,max(sizes)),dtype=np.int8)).to('npu')
    guard=torch.full((256,),-128,dtype=torch.int8,device='npu')
    a,b,c=[torch.npu.Event(enable_timing=True) for _ in range(3)]
    with torch.npu.stream(stream):
        pause(0)
        for e in (a,b,c): e.record()
    sync()
    fence()
    records=[]
    def sample(root,band,op,n,rd):
        peer=(root+band+1)%4
        me=root==rank
        write=op[1]=='W'
        src=(me==write)
        bands=[band] if rank in (root,peer) else []
        for i in range(3):
            mem[i,:n+256].fill_(-128)
            if i in bands and src: mem[i,:n].copy_(pattern[i,:n])
        sync()
        fence()
        if me:
            if rd<0: log('SMOKE_START',root,peer,op,n)
            def transfer():
                if op[0]=='A':
                    ep.fan(n,int(not write),band)
                else:
                    rc=service.lib.DgPost(service.ctx,int(write),n,stream.npu_stream,band,0)
                    if rc: raise RuntimeError(('DgPost',op,rc))
            with torch.npu.stream(stream):
                if rd<0:
                    transfer()
                else:
                    for k in range(2): transfer()
                    stream.synchronize()
                    for count,ticks in ((1,4),(5,8),(1,8),(5,4)):
                        t=time.monotonic_ns()
                        a.record()
                        pause(ticks*1000000)
                        b.record()
                        for k in range(count): transfer()
                        c.record()
                        host=(time.monotonic_ns()-t)/1e6
                        c.synchronize()
                        delay=a.elapsed_time(b)
                        ms=b.elapsed_time(c)/count
                        assert ms>0 and delay>0, (ms,delay)
                        records.append(dict(layer=layer,root=rank,peer=peer,band=band,op=op,n=n,round=rd,reps=count,sleep=ticks,
                            delay_ms=delay,submit_ms=host,valid=host<delay,ms=ms,GBs=n/(ms*1e6)))
            sync()
        fence()
        for i in range(3):
            if i in bands:
                if not torch.equal(mem[i,:n],pattern[i,:n]):
                    raise AssertionError(('DATA',rank,root,peer,op,n,rd,i,mem[i,:12].tolist(),pattern[i,:12].tolist()))
            elif not bool((mem[i,:n]==-128).all().item()):
                raise AssertionError(('OTHER',rank,root,peer,op,n,rd,i))
            if not torch.equal(mem[i,n:n+256],guard): raise AssertionError(('GUARD',rank,root,peer,op,n,rd,i))
        sync()
        fence()
        if me and rd<0: log('SMOKE_OK',root,peer,op,n)
    for op in methods:
        for root in range(4):
            for band in range(3): sample(root,band,op,M,-1)
    for sn,n in enumerate(sizes):
        for rd in range(4):
            for j in range(4):
                root=(sn+rd+j)%4
                for step in range(3):
                    band=(step+rd+sn+root)%3
                    for k in range(4): sample(root,band,methods[(k+root+rd+sn+band)%4],n,rd)
        (run/f'rank{rank}.json').write_text(json.dumps(records))
        out={}
        for op in methods:
            seqdata=[r for r in records if r['n']==n and r['op']==op and r['valid']]
            out[op]=[round(statistics.median(r['GBs'] for r in seqdata if r['reps']==cnt),2) for cnt in (1,5)]
        log('RESULT',rank,n,out)
    assert len(records)==1536
    log('DONE',rank,len(records),sum(r['valid'] for r in records))
def main():
    torch.npu.set_device(rank)
    dg=importlib.import_module('afd_deep_gemm')
    assert Path(dg._C.__file__).resolve().parent==Path('afd_deep_gemm').resolve()
    dist.init_process_group('hccl',device_id=torch.device('npu',rank),timeout=timedelta(seconds=600))
    assert dist.get_world_size()==8
    dist.all_reduce(torch.ones(1,device='npu'))
    sync()
    store=dist.PrefixStore('one',dist.distributed_c10d._get_default_store())
    buf=dg.AsyncMegaBuffer(dist.group.WORLD,attn_ranks_per_dp=1)
    assert buf.combine_transport=='urma' and not buf.ffn_profile
    sync()
    if rank<4: work(buf,store)
    store.set('finish'+str(rank),'1')
    store.wait(['finish'+str(i) for i in range(8)],timedelta(seconds=590))
    if rank<4: buf.return_service.close()
    buf.closed=True
    buf._barrier('exit')
    del buf
    gc.collect()
    dist.destroy_process_group()
if __name__=='__main__': main()

PY
run=$(mktemp -d "$PWD/test-XXXXXXXX")
for layer in 0 1;do
    out="$run/layer$layer"
    mkdir "$out"
    export SINGLE_CCU_LAYER=$layer ASCEND_PROCESS_LOG_PATH="$out/logs" ASCEND_GLOBAL_LOG_LEVEL=2
    mkdir -p "$ASCEND_PROCESS_LOG_PATH"
    echo "START_ONE layer=$layer $(date -Is)"
    if ! timeout --kill-after=20s 620s python3 -m torch.distributed.run --standalone --nproc-per-node=8 --module one_bench "$out" 2>&1 |tee "$out/full.log" | grep --line-buffered -Ea '^(LINK |CCU_|SMOKE_OK|RESULT |DONE )';then
        grep -aiE 'error|fail|traceback|\.py", line |Assertion|exception|not supported' "$out/full.log"|head -60|cut -c1-295 || :
        tail -25 "$out/full.log" |cut -c1-260
        exit 1
    fi
    grep -a 'LINK ' "$out/full.log" > "$out/links.txt" || :
    grep -aE 'SMOKE_OK|DONE ' "$out/full.log" > "$out/validation.txt" || :
    python3 -m zipfile -c "$run/layer$layer.zip" "$out"/rank*.json "$out/links.txt" "$out/validation.txt"
    sha256sum "$run/layer$layer.zip"
    echo "DONE_ONE $layer $(date -Is)"
done
python3 -m zipfile -c "$run/one.zip" "$run"/layer*.zip
sha256sum "$run/one.zip"
echo "ALL_ONE_OK $(date -Is)"
echo "MEASUREMENT=$run/one.zip"
