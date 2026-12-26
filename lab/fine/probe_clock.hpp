// Private JIT sources only. No fences or resource reservations for probes.
// Frame order is chronological within a single slot-0 submission.
#pragma once
#if DG_LEVEL
#define DG_PARAM , __gm__ uint64_t* marks
#define DG_PASS , marks
#define DG_ARG , __gm__ uint64_t* frames
#define DG_NOW static_cast<uint64_t>(asc_get_system_cycle())
#define DG_WRITE(i, x) asc_store_dev(marks + (i), static_cast<uint64_t>(x))
#define DG_CLOCK(i) DG_WRITE(i, DG_NOW)
#define DG_START(frame, idx) auto marks = frames + (96 * (frame) + (idx)) * 32; DG_CLOCK(0)
#define DG_MIX(frame, core) \
    uint32_t row_id = core; \
    if ASCEND_IS_AIV { row_id += 32 * (1 + asc_get_sub_block_id()); } \
    DG_START(frame, row_id)
#else
#define DG_PARAM
#define DG_PASS
#define DG_ARG
#define DG_CLOCK(i)
#define DG_WRITE(i, x)
#define DG_START(frame, idx)
#define DG_MIX(frame, core)
#endif
#if DG_LEVEL >= 2
#define DG_ACCUM uint64_t dispatch_ticks = 0, middle_ticks = 0, ring_ticks = 0
#define DG_BEGIN const uint64_t t_wait = DG_NOW
#define DG_END(acc) (acc) += DG_NOW - t_wait
#define DG_FLUSH DG_WRITE(10, dispatch_ticks); DG_WRITE(11, middle_ticks); DG_WRITE(12, ring_ticks)
#define DG_BLOCK(i, b) do { \
    if ((b) == 1) DG_CLOCK(i); \
    if (((b) & 15) == 0 && (b) <= 96) DG_CLOCK((i) + (b) / 16); \
    if ((b) == num_routed_m_blocks) DG_CLOCK((i) + 7); \
} while (0)
#else
#define DG_ACCUM
#define DG_BEGIN
#define DG_END(acc)
#define DG_FLUSH
#define DG_BLOCK(i, b)
#endif
