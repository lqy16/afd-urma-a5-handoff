// Private diagnostic build only. A core owns its header and its append-only stream.
// Keep raw cycles, including for unsuccessful waits. Never add a pipe drain here.
#pragma once
#include <deep_gemm/ascend.hpp>
#include <c_api/cache_ctrl/cache_ctrl.h>

#if DG_LEVEL >= 3
struct DgTimeline {
    __gm__ uint64_t* dst;
    uint32_t used;
    uint32_t limit;
    bool detail;

    __aicore__ __forceinline__ void emit(uint64_t code, uint64_t from, uint64_t to) {
        const uint32_t i = used++;
        if (i < limit) {
            asc_store_dev(dst + i * 3, code);
            asc_store_dev(dst + i * 3 + 1, from);
            asc_store_dev(dst + i * 3 + 2, to);
        }
    }
};
// 384 headers, then 384 counters. 4 frames x 96 lanes. Core 0 of
// each role has a separate, larger stream for the instruction-level run.
__aicore__ inline DgTimeline dg_log(__gm__ uint64_t* frames, uint32_t row) {
    const bool detail = DG_LEVEL == 4 && row % 32 == 0;
    const uint32_t total = 4 * 96, normal = 16384, extra = 524288;
    const uint32_t slot = detail ? total * normal + (row / 32) * extra : row * normal;
    return {frames + 33 * total + 3 * slot, 0, detail ? extra : normal, detail};
}

#undef DG_START
#undef DG_PARAM
#undef DG_PASS
#define DG_START(frame, idx) \
    const uint32_t trace_row = 96 * (frame) + (idx); \
    auto marks = frames + trace_row * 32; DG_CLOCK(0); \
    DgTimeline trace_log = dg_log(frames, trace_row)
#define DG_PARAM , __gm__ uint64_t* marks, DgTimeline& trace_log
#define DG_PASS , marks, trace_log
#define FINE_IN DgTimeline& trace_log,
#define FINE_OUT trace_log,
#define FINE_FINISH() asc_store_dev(frames + 32 * 384 + trace_row, uint64_t(trace_log.used))
#define FINE_START(x) const uint64_t x = DG_NOW
#define FINE_VAR(x, expr) const uint32_t x = (expr)
#define FINE_PUT(t, code) do { const uint64_t finish_tick = DG_NOW; trace_log.emit((code), (t), finish_tick); } while (0)
#define FINE_WAIT(t, code, acc) do { const uint64_t wend = DG_NOW; (acc) += wend - (t); trace_log.emit((code), (t), wend); } while (0)
#else
#define FINE_IN
#define FINE_OUT
#define FINE_FINISH()
#define FINE_START(x)
#define FINE_VAR(x, expr)
#define FINE_PUT(t, code)
#define FINE_WAIT(t, code, acc) DG_END(acc)
#endif

#if DG_LEVEL == 4
#define MICRO_START(x) const uint64_t x = trace_log.detail ? DG_NOW : 0
#define MICRO_PUT(t, code) do { if (trace_log.detail) { FINE_PUT(t, code); } } while (0)
#else
#define MICRO_START(x)
#define MICRO_PUT(t, code)
#endif

// Event, phase, M block, N block, local expert, K/row, slot, auxiliary.
#define DG_KEY(ev, ph, m, n, e, k, s, a) (uint64_t(ev) | (uint64_t(ph) << 8) | \
    ((uint64_t(m) & 4095) << 12) | ((uint64_t(n) & 255) << 24) | \
    ((uint64_t(e) & 255) << 32) | ((uint64_t(k) & 255) << 40) | \
    ((uint64_t(s) & 255) << 48) | ((uint64_t(a) & 255) << 56))
#define DG_TASK(ev, k, s, a) DG_KEY(ev, block_phase, pool_block_idx, n_block_idx, \
    is_shared ? 255 : expert_cursors[layer_idx].local_expert_idx, k, s, a)
#define DG_EPI(ev, s) DG_KEY(ev, epi.phase, pool_block_idx, epi.task_idx % num_n_blocks, \
    (is_shared || !is_linear1) ? 255 : epi.expert.local_expert_idx, 0, s, 0)
