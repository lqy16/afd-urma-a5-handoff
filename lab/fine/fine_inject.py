# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Add diagnostic-only instrumentation to the private JIT copy, never the service."""

import argparse
import re
from pathlib import Path

import probe_build as base
from build_abc import replace


# Every hook anchors a unique statement in the pinned source. Fail the build
# rather than silently measuring a different instruction when sources change.
def around(src, start, key, end=None, full=False):
    if src.count(start) != 1:
        raise ValueError(start)
    i = src.index(start)
    j = src.index(";", src.index(end, i) if end else i) + 1
    prefix = "FINE" if full else "MICRO"
    return (
        src[:i]
        + "{ "
        + prefix
        + "_START(trace_tick); "
        + src[i:j]
        + " "
        + prefix
        + "_PUT(trace_tick, "
        + key
        + "); }"
        + src[j:]
    )


def part(src, start, end, fn):
    a = src.index(start)
    b = src.index(end, a)
    return src[:a] + fn(src[a:b]) + src[b:]


def cube(x):
    # One parent per scheduled (phase, M, N), including shared tasks. Wait
    # records use the very same cycle samples as the three aggregate fields.
    x = replace(
        x,
        "// Decode the GEMM task",
        "FINE_START(gemm_begin);\n        // Decode the GEMM task",
    )
    x = replace(
        x,
        "asc_store_dev(num_issued_gemms_ptr, ++ num_issued_gemms);",
        """asc_store_dev(num_issued_gemms_ptr, ++ num_issued_gemms);
        FINE_PUT(gemm_begin, DG_TASK(1, 0, input_block_idx, valid_m));""",
    )
    acc = "is_linear1 ? dispatch_ticks : middle_ticks"
    x = replace(
        x,
        f"DG_END({acc});",
        f"FINE_WAIT(t_wait, DG_TASK(is_linear1 ? 2 : 3, 0, input_block_idx, 0), {acc});",  # noqa: E501
    )
    x = replace(
        x,
        "DG_END(ring_ticks);",
        "FINE_WAIT(t_wait, DG_TASK(4, 0, input_block_idx, 0), ring_ticks);",
    )
    # The detailed pass records issue windows for movement, MADs, FIX and
    # pipeline credits. These are not physical execution times of each pipe.
    for n, call, slot, end, aux in [
        (10, "wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty", "sf_stage_idx", None, "0"),
        (11, "copy_gm_to_l1_mx(l1_sfb", "sf_stage_idx", None, "0"),
        (
            12,
            "copy_gm_to_l1(l1a",
            "l1_stage_idx",
            "notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull",
            "0",
        ),
        (13, "wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull", "l1_stage_idx", None, "0"),
        (14, "wait_intra_block<PIPE_MTE1, 0>(kL1BFull", "l1_stage_idx", None, "0"),
        (
            15,
            "copy_l1_to_l0a(l0a_mad",
            "l0a_stage_idx",
            "copy_l1_to_l0a_mx(",
            "k_mad_idx / MAD_K",
        ),
        (
            16,
            "copy_l1_to_l0b(l0b_stage",
            "l0b_stage_idx",
            "notify<PIPE_MTE1, PIPE_M>(kL0Full",
            "(k_mad_idx / MAD_K)*4+n_idx/MAD_N",
        ),
        (17, "wait<PIPE_MTE1, PIPE_M>(kL0Full", "l0b_stage_idx", None, "n_idx/MAD_N"),
        (
            18,
            "mad(l0c_mad,",
            "l0b_stage_idx",
            "notify<PIPE_M, PIPE_MTE1>(kL0Empty",
            "(k_mad_idx / MAD_K)*4+n_idx/MAD_N",
        ),
        (
            19,
            "wait_intra_block<PIPE_FIX, 1>(is_linear1",
            "fix_stage_idx",
            None,
            "n_idx/MAD_N",
        ),
        (20, "copy_l0c_to_ub(", "fix_stage_idx", None, "n_idx/MAD_N"),
        (21, "copy_l0c_to_gm(", "fix_stage_idx", None, "n_idx/MAD_N"),
        (
            22,
            "notify_intra_block<PIPE_FIX, 1>(is_linear1",
            "fix_stage_idx",
            None,
            "n_idx/MAD_N",
        ),
        (
            23,
            "notify_intra_block<PIPE_MTE1, 0>(kL1BEmpty, l1_stage_idx",
            "l1_stage_idx",
            None,
            "0",
        ),
        (24, "asc_copy_gm2l1_align(l1b", "l1_stage_idx", None, "0"),
        (25, "wait<PIPE_MTE2, PIPE_MTE1>(kSFFull", "sf_stage_idx", None, "0"),
        (
            26,
            "notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx",
            "l1_stage_idx",
            None,
            "0",
        ),
    ]:
        x = around(x, call, f"DG_TASK({n}, k_idx/BLOCK_K, {slot}, {aux})", end)
    for pattern, code, slot in [
        ("wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);", 27, "l0b_stage_idx"),
        ("wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx);", 28, "l1_stage_idx"),
    ]:
        if x.count(pattern) != 2:
            raise ValueError(pattern)
        x = x.replace(
            pattern,
            "{ MICRO_START(tx); "
            + pattern
            + f" MICRO_PUT(tx, DG_TASK({code}, k_idx/BLOCK_K, {slot}, 0)); }}",
        )
    return x


def weights(x):
    x = replace(
        x,
        "// Select task weights",
        """FINE_START(weight_begin);
        // Select task weights""",
    )
    i = x.rindex("\n    }\n}")
    x = (
        x[:i]
        + """
        FINE_PUT(weight_begin, DG_KEY(5, block_phase, pool_block_idx, n_block_idx,
            expert_cursors[layer_idx].local_expert_idx, 0, 0, 0));"""
        + x[i:]
    )
    for n, call, slot, end in [
        (30, "wait<PIPE_V, PIPE_MTE2>(kFP4Empty", "fp4_stage_idx", None),
        (
            31,
            "copy_gm_to_ub(ub_fp4",
            "fp4_stage_idx",
            "notify<PIPE_MTE2, PIPE_V>(kFP4Full",
        ),
        (32, "wait<PIPE_MTE2, PIPE_V>(kFP4Full", "fp4_stage_idx", None),
        (33, "wait<PIPE_MTE3, PIPE_V>(kNZEmpty", "nz_stage_idx", None),
        (
            34,
            "vf_cast_fp4_to_fp8_scaled<",
            "nz_stage_idx",
            "notify<PIPE_V, PIPE_MTE3>(kNZFull",
        ),
        (35, "wait<PIPE_V, PIPE_MTE3>(kNZFull", "nz_stage_idx", None),
        (36, "wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty", "l1b_stage_idx", None),
        (37, "asc_copy_ub2l1(", "l1b_stage_idx", "notify<PIPE_MTE3, PIPE_V>(kNZEmpty"),
    ]:
        x = around(
            x,
            call,
            f"DG_KEY({n},block_phase,pool_block_idx,n_block_idx,expert_cursors[layer_idx].local_expert_idx,k_idx/BLOCK_K,{slot},nz_stage_idx)",
            end,
        )
    return x


def epilogue(x):
    x = around(
        x,
        "wait_intra_block<PIPE_S, 1>(kLinear2Full",
        "DG_EPI(7, epi.num_completed_gemms % kNumEpilogueStages)",
        "notify_intra_block<PIPE_S, 1>(kLinear2Empty",
        True,
    )
    x = replace(
        x,
        "const uint32_t stage_m_begin =",
        "FINE_START(epi_begin);\n            const uint32_t stage_m_begin =",
    )
    anchor = "notify_intra_block<PIPE_MTE3, 1>(kLinear1Empty, stage_idx);"
    x = replace(
        x, anchor, anchor + "\n            FINE_PUT(epi_begin,DG_EPI(6,stage_idx));"
    )
    for n, start, end in [
        (
            40,
            "wait<PIPE_V, PIPE_MTE2>(kTopkEmpty",
            "notify<PIPE_MTE2, PIPE_V>(kTopkFull",
        ),
        (41, "wait_intra_block<PIPE_V, 1>(kLinear1Full", None),
        (42, "wait<PIPE_MTE2, PIPE_V>(kTopkFull", None),
        (43, "vf_swiglu_quant<true", None),
        (44, "vf_swiglu_quant<false", None),
        (
            45,
            "notify<PIPE_V, PIPE_MTE3>(kQuantFull",
            "wait<PIPE_V, PIPE_MTE3>(kQuantFull",
        ),
        (
            46,
            "copy_ub_to_gm(dst, ub_ptr",
            "notify_intra_block<PIPE_MTE3, 1>(kLinear1Empty",
        ),
    ]:
        x = around(x, start, f"DG_EPI({n},stage_idx)", end)
    return x


def traffic(x, send, split):
    flow = "push" if send else "pull"
    ph = 2 if send else 1
    id_ = 9 if send else 8
    loop = "for (uint32_t step_idx = 0; step_idx < (kLowLatency ?"
    pos = x.index(loop)
    end = x.index(f"if ({flow}.m_idx_in_block >= {flow}.valid_m)", pos)
    x = (
        x[:end]
        + f"""FINE_PUT(move_begin, DG_KEY({id_}, {ph}, {flow}.pool_block_idx, 0,
            {flow}.expert.local_expert_idx, move_row, move_slot,
            ({flow}.m_idx_in_block - move_row)/kNumAICores));
        """
        + x[end:]
    )
    x = (
        x[:pos]
        + f"""FINE_VAR(move_row, {flow}.m_idx_in_block);
        FINE_VAR(move_slot, {flow}.stage_idx);
        FINE_START(move_begin);
        """
        + x[pos:]
    )
    if send:
        # L4 counts descriptor construction. The NIC accesses the payload asynchronously.
        return around(x, "queue->head = jetty.write_at(",
                      "DG_KEY(57,2,push.pool_block_idx,0,push.expert.local_expert_idx,m_idx_in_block,0,combine_metadata >> 24)")
    else:
        peer = "member" if split else "src_rank_idx"
        calls = [
            (50, "wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty", None),
            (
                51,
                "copy_gm_to_ub(ub_pull_token",
                "notify<PIPE_MTE2, PIPE_MTE3>(kPullFull",
            ),
            (52, "wait<PIPE_MTE2, PIPE_MTE3>(kPullFull", None),
            (
                53,
                "copy_ub_to_gm(kWorkspace.routed.l1_acts.data",
                "notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty",
            ),
        ]
    for n, start, end in calls:
        x = around(
            x,
            start,
            f"DG_KEY({n},{ph},{flow}.pool_block_idx,0,{flow}.expert.local_expert_idx,m_idx_in_block,stage_idx,{peer})",
            end,
        )
    return x


def reduction(x, split):
    if split:
        x = replace(
            x, "void combine_reduce(GM buffer", "void combine_reduce(FINE_IN GM buffer"
        )
        x = replace(
            x,
            "combine_reduce(buffer, output, count",
            "combine_reduce(FINE_OUT buffer, output, count",
        )
        x = around(
            x,
            "wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, stage_idx)",
            "DG_KEY(62,0,token_idx,token_idx>>12,255,0,stage_idx,0)",
            "notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, stage_idx)",
            True,
        )
        return around(x, "comm::wait_for_block<kA>(buffer, rank,", "63", full=True)
    raise ValueError("async recv only")


def urma(x):
    # Each AIV1 retires a fenced group before it can submit the next group.
    # Keep a single local timestamp, with no extra CQ poll or pipeline drain.
    x = replace(x, "    // Send BF16 rows",
                  "    uint64_t cq_begin = 0;\n    // Send BF16 rows")
    x = replace(x, "            queue->start_head = queue->head;",
        """            FINE_PUT(cq_begin, DG_KEY(65, 2, push.pool_block_idx - 1, 0, 255, 0, 0, 0));
            queue->start_head = queue->head;""")
    x = replace(x, "            push.pending = checkpoint",
                  "            FINE_START(submit);\n            push.pending = checkpoint")
    x = replace(x, "            jetty.commit();",
        """            jetty.commit();
            const uint64_t posted = DG_NOW;
            trace_log.emit(DG_KEY(64,2,push.pool_block_idx-1,0,255,0,0,push.pending), submit, posted);
            if (push.pending) cq_begin = posted;""")
    x = around(x, "comm::wait_for_block<kWorkspace>(buffer, rank_idx, layout::kCombineSent, num_routed_m_blocks - 1", "66", full=True)
    return x


def inject(x, name):
    # Forward a private per-core append cursor down the original helper calls.
    if name == "async_attn_recv":
        x = base.gemm(x, traffic=False)
    if name != "async_attn_send":
        x = part(x, "void aic_gemm_pipeline(", "void aiv1_epilogue_comm(", cube)
        x = part(
            x,
            "const auto advance_epilogue =",
            "epi.phase = sched::BlockPhase::kNone;",
            epilogue,
        )
        if name != "async_attn_recv":
            x = base.signature(x, "DG_PARAM", "aiv0_weight_pipeline")
            x = base.change_call(x, "aiv0_weight_pipeline")
            x = part(
                x, "void aiv0_weight_pipeline(", "void aic_gemm_pipeline(", weights
            )
            for send, anchor in [
                (False, "const auto advance_dispatch_pull ="),
                (True, "const auto advance_combine_push ="),
            ]:
                x = part(
                    x,
                    anchor,
                    "\n    };",
                    lambda y, send=send: traffic(y, send, name == "async_mega_ffn"),
                )
        if name != "async_mega_ffn":
            x = reduction(x, name == "async_attn_recv")
    if name == "async_mega_ffn":
        x = urma(x)
    return x.replace("DG_CLOCK(1);", "DG_CLOCK(1); FINE_FINISH();")


def generate(dst):
    base.generate(dst)
    inc = dst / base.INCLUDE
    (inc / "fine_clock.hpp").write_bytes((base.ROOT / "fine_clock.hpp").read_bytes())
    for name in base.FILES:
        path = inc / (name + ".hpp")
        src = path.read_text()
        # L0 uses the original device source and original kernel ABI.
        orig = inc / (name + "_plain.hpp")
        orig.write_bytes((base.ROOT / base.INCLUDE / path.name).read_bytes())
        path.write_text(
            f"#if DG_LEVEL < 3\n#include <deep_gemm/{orig.name}>\n#else\n"
            + replace(
                inject(src, name),
                "#include <deep_gemm/probe_clock.hpp>",
                "#include <deep_gemm/probe_clock.hpp>\n#include <deep_gemm/fine_clock.hpp>",  # noqa: E501
            )
            + "\n#endif\n"
        )
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("target", type=Path)
    generate(p.parse_args().target)
