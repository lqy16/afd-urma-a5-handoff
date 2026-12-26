#!/usr/bin/env bash
set -eo pipefail
base=$(cd "$(dirname "$0")" && pwd -P)
src="$base/src1/csrc/npu/deep_gemm"  # pinned by run.py
lab="$base/single-1"
mkdir "$lab"
cd "$lab"
mkdir -p build afd_deep_gemm
cp -R "$src"/{env.sh,setup.py,third-party,csrc,build_return.sh,aicpu} .
cp -R "$src"/afd_deep_gemm/{include,mega,__init__.py} afd_deep_gemm/
source ./env.sh
set -u
python3 -B - <<'PATCH'
"""Generate the stand-alone matrices in a private copy of the DG source."""
from pathlib import Path
def change(path, old, new):
    p=Path(path)
    s=p.read_text()
    if s.count(old)!=1: raise RuntimeError((path, old[:50], s.count(old)))
    p.write_text(s.replace(old,new))
h='afd_deep_gemm/include/deep_gemm/'
change(h+'layout/async_capacity.hpp','kCapacity = 4096;', 'kCapacity = 32768;')
# HCCL 950 UdmaSqOpcode (udma_data_struct.h): WRITE=3, READ=6.
# Remote operand and local SGE keep their positions. The READ's SGE is the destination.
change(h+'comm/urma.hpp','const void* src, uint32_t num_bytes) {','const void* src, uint32_t num_bytes, bool read_op=false) {')
change(h+'comm/urma.hpp','wqe[0] = kWriteHeader | owner | slot_idx;', '''constexpr uint64_t kReadHeader = (kWriteHeader & ~(255ULL<<40)) | (6ULL<<40);
        wqe[0] = (read_op ? kReadHeader : kWriteHeader) | owner | slot_idx;''')
Path(h+'single_urma.hpp').write_text("""#pragma once
#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/async_mega.hpp>
#include <deep_gemm/comm/urma.hpp>
#include <deep_gemm/comm/mega_moe.hpp>
namespace deep_gemm::mega_moe::split {
constexpr PipeEvent<PIPE_MTE3, PIPE_S> fan_done{0};
template<int Peers>
__global__ __vector__ void single_urma_impl(layout::SymBuffer sym, __gm__ void* channels,
                                    uint32_t n, uint32_t read_op, uint32_t i) {
    asc_init();
    if (block_idx != 0 || i >= Peers) return;
    const uint32_t other=(sym.rank_idx+i+1)%4;
    const uint32_t idx=other<sym.rank_idx ? other : other-1;
    constexpr uint32_t align=64;
    using State=urma::State<4>;
    constexpr uint32_t desc=aligned(static_cast<uint32_t>(sizeof(State)),align);
    auto st=reinterpret_cast<__ubuf__ State*>(static_cast<uint64_t>(0));
    auto wqe=reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uint64_t>(desc));
    using Q=urma::Jetty<4,1,2,fan_done>;
    Q jetty(st,wqe,channels,sym.rank_idx,idx);
    assert(st->completed==st->completions);
    const uint64_t off=(16ull<<20)+i*(256ull<<20);
    jetty.begin_stage(st->head);
    st->head=jetty.write_at(st->head,other,off,local_base(sym)+off,n,read_op!=0);
    jetty.append_checkpoint(st->head);
    jetty.advance_checkpoint();
    jetty.flush_stage();
    wait<PIPE_MTE3,PIPE_S>(fan_done,0);
    asc_sync_data_barrier(DSB_DDR);
    jetty.commit();
    mega_moe::comm::wait_until([&]() __aicore__ {return jetty.poll()==st->completions;},
        [&]() __aicore__ {mega_moe::comm::print_local_timeout(sym.rank_idx);});
}
}
""")
api='csrc/apis/async_mega.hpp'
change(api,'static void register_apis(py::module_& m) {','''static const std::string fan_src=R"(
#include <deep_gemm/single_urma.hpp>
static void __instantiate() {
    auto p=reinterpret_cast<void*>(&deep_gemm::mega_moe::split::single_urma_impl<3>);
}
)";
static void register_apis(py::module_& m) {
    m.def("_fan_compile", [](const std::string& ver,const std::string& root) {
        auto compiler=make_jit(ver,root,3510);
        return compiler->compile_without_load("single_urma",fan_src).string();
    });''')
change(api,'        .def("inputs", &Endpoint::inputs)','''        .def("fan_mem", [](Endpoint& ep) {
            DJ_HOST_ASSERT(ep.rank<4 && ep.handle.buffer.nbytes() >= (784ull<<20));
            return ep.handle.buffer.narrow(0,16LL<<20,768LL<<20);
        })
        .def("fan", [](Endpoint& ep,uint32_t n,uint32_t read_op,uint32_t band) {
            DJ_HOST_ASSERT(ep.rank<4 && ep.combine_channels!=nullptr && n>0 && n<=(240u<<20) && read_op<=1 && band<3);
            const auto kernel=jit->compile("single_urma",fan_src);
            auto stream=get_current_npu_stream();
            auto sym=ep.address();
            jit->launch(kernel,{.stream=stream,.num_blocks=1},sym,ep.combine_channels,n,read_op,band);
        })
        .def("inputs", &Endpoint::inputs)''')
# Log only non-secret endpoint fingerprints; do not include any memory registration data.
def loglink(kind,src,rmt,layer,link):
    return """
    {
        const auto& q="""+link+""";
        auto fp=[](const auto& e) {
            unsigned long long v=1469598103934665603ull;
            for (auto a:e.commAddr.raws) v=(v^static_cast<unsigned char>(a))*1099511628211ull;
            for (auto a:e.loc.raws) v=(v^static_cast<unsigned char>(a))*1099511628211ull;
            return v;
        };
        std::printf("LINK """+kind+""" %u %u %u %llx %llx\\n", unsigned("""+src+"""),unsigned("""+rmt+"""),unsigned("""+layer+"""),fp(q.srcEndpointDesc),fp(q.dstEndpointDesc));
    }
"""
change('csrc/backends/urma.hpp','            peers.push_back(links[link_idx]);',
       '            peers.push_back(links[link_idx]);\n            if (rank_idx<4 && peer_idx<4) '+loglink('aiv','rank_idx','peer_idx','layer','links[link_idx]'))
cc='aicpu/ccu.cpp'
change(cc,'#include <cstdio>', '#include <cstdio>\n#include <cstdlib>')
change(cc,'    CHECK(HcclRankGraphGetLinks(comm,0,rank,other,&links,&count));','''    const char* env=std::getenv("SINGLE_CCU_LAYER");
    if (!env || (env[0]!='0' && env[0]!='1') || env[1]!='\\0') return -10;
    const uint32_t layer=static_cast<uint32_t>(env[0]-'0');
    CHECK(HcclRankGraphGetLinks(comm,layer,rank,other,&links,&count));''')
change(cc,'    if (j==count) return -4;', '    if (j==count) return -4;'+loglink('ccu','rank','other','layer','links[j]'))
change(cc,'CcuResult read_bands(CcuKernelArg arg) {','template<bool Write> CcuResult fan_bands(CcuKernelArg arg) {')
change(cc,'            DG_CCU_CALL(ccu::Read(channels[i],local[i],remote[i],bytes[i],done[i],1));','''            if constexpr (Write) {
                DG_CCU_CALL(ccu::Write(channels[i],remote[i],local[i],bytes[i],done[i],1));
            } else {
                DG_CCU_CALL(ccu::Read(channels[i],local[i],remote[i],bytes[i],done[i],1));
            }''')
# Both directions use identical CCU channel handles and the same stream/thread.
change(cc,'for (unsigned s=0;s<slots;++s) {\n        service->streams[s]', 'for (unsigned s=0;s<1;++s) {\n        service->streams[s]')
change(cc,'const void* args[]={h.channels};','const void* args[]={service->links[0].channels};')
change(cc,'reinterpret_cast<void*>(read_bands)','(s ? reinterpret_cast<void*>(fan_bands<true>) : reinterpret_cast<void*>(fan_bands<false>))')
change(cc,'CCU_KERNELS_OK streams=2 kernels=2','CCU_KERNELS_OK streams=1 kernels=2')
change(cc,'"ShardRead%u"','"Single%u"')
p=Path(cc)
p.write_text(p.read_text().split('extern "C" int DgPost(')[0]+"""
extern "C" int DgPost(Service* svc, uint32_t write, uint64_t n, aclrtStream stream,
                      uint32_t band, uint32_t) {
    if (!svc || svc->streams[0]!=stream || band>=peers || write>1 || !n || n>(240ull<<20)) return -1;
    auto& h=svc->links[0];
    uint64_t packet[words]={svc->key};
    for(unsigned i=0;i<peers;++i) {
        const uint64_t off=(16ull<<20)+i*(256ull<<20);
        if(off+n>svc->p.region_bytes)return -2;
        const auto k=1+i*fields;
        packet[k]=svc->p.base+off;
        packet[k+1]=h.remote[i]+off;
        packet[k+2]=h.remote_key[i];
        packet[k+3]=(i==band ? n : 0);
    }
    CHECK(HcommCcuKernelLaunch(h.thread,svc->links[write].kernel,packet,words));
    return 0;
}
""")

PATCH
export MAX_JOBS=6 AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_FFN_PROFILE=0 AFD_DG_SOURCE_ORDER=interleaved DG_JIT_CACHE_DIR="$lab/build/jit"
mkdir -p "$DG_JIT_CACHE_DIR"
function check_step() {
 local f=$1;shift
 echo "BEGIN $f $(date -Is)"
 if ! "$@" >"$f.log" 2>&1;then
   grep -nEi 'error:|failed|Error |Exception|Traceback|error \[' "$f.log"|head -32 |cut -c1-450 || :
   tail -22 "$f.log" |cut -c1-398
   exit 1
 fi
 echo "PASS $f $(date -Is)"
}
cat > compile.py <<'PY'
from pathlib import Path
import afd_deep_gemm as dg
import torch
assert Path(dg._C.__file__).resolve().parent == Path('afd_deep_gemm').resolve()
d=Path(dg._C._fan_compile(dg.__version__,dg._ROOT))
assert (d/'kernel.o').read_bytes()[:4]==b'\x7fELF'
assert not torch.npu.is_initialized()
print("OFFLINE_OK",d,dg._C._async_dims)
PY
check_step ccu bash build_return.sh
check_step host python3 -B setup.py build_ext --inplace
check_step device python3 -B compile.py
cat device.log |tail -3
echo FAN_BUILD_OK "$lab"
