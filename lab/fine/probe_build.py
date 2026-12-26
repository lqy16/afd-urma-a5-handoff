# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Generate inspectable, private host + device sources for the A5 timeline study."""

import difflib
import re
import shutil
from pathlib import Path

from build_abc import replace

ROOT = Path(__file__).resolve().parent
INCLUDE = Path("afd_deep_gemm/include/deep_gemm")
FILES = ("async_mega_ffn", "async_attn_send", "async_attn_recv")

# Runtime is already owned by the JIT. Hold a reference to the scratch tensor
# until the runner explicitly detaches it after stream synchronization.
HOST = r"""
    int probe_level = 0, variant = 0;
    torch::Tensor scratch;
    std::string source_prefix(bool attn) const {
        return std::string("#define DG_LEVEL ")
            + std::to_string(probe_level)
            + "\n#define DG_CASE " + std::to_string(attn ? 0 : variant) + "\n";
    }
    int64_t* trace_ptr() const {
        DJ_HOST_ASSERT(scratch.defined());
        return scratch.data_ptr<int64_t>();
    }
"""
API = r"""
    m.def("_probe", [](int level, int variant, std::optional<torch::Tensor> storage) {
        auto& rt = *deep_gemm::runtime.operator->();
        DJ_HOST_ASSERT((level == 0 || level == 3 || level == 4) && variant == 0);
        if (storage) {
            DJ_HOST_ASSERT(storage->is_contiguous() && storage->numel() == 384 * 33 + 3 * (384 * 16384 + 12 * 524288));
            DJ_HOST_ASSERT(storage->scalar_type() == torch::kInt64
                           && !storage->is_cpu());
        }
        rt.scratch = storage.value_or(torch::Tensor());
        rt.probe_level = level;
        rt.variant = variant;
    });
"""


def launch(src, attn):
    flag = "true" if attn else "false"
    src = replace(
        src,
        "return fmt::format(",
        f"return runtime->source_prefix({flag}) + fmt::format(",
    )
    start = src.index("    jit->launch(")
    call = src[start : src.index(");", start) + 2]
    return replace(
        src,
        call,
        "    if (runtime->probe_level) {\n    "
        + call[:-2]
        + ", runtime->trace_ptr());\n    } else {\n    "
        + call
        + "\n    }",
    )


def before(src, anchor, text):
    return replace(src, anchor, text + "\n    " + anchor)


def after(src, anchor, text):
    return replace(src, anchor, anchor + "\n    " + text)


def signature(src, arg, func):
    pos = src.index(") {", src.index("void " + func + "("))
    return src[:pos] + " " + arg + src[pos:]


def change_call(src, func):
    match = re.search(r"\n +" + func + r"<[^;]+?\);", src)
    if not match:
        raise ValueError(func)
    return replace(src, match[0], match[0][:-2] + " DG_PASS);")


def gemm(src, *, traffic=True):
    src = signature(src, "DG_PARAM", "aic_gemm_pipeline")
    src = change_call(src, "aic_gemm_pipeline")
    src = before(src, "bool routed_l1b_initialized = false;", "DG_ACCUM;")
    src = after(
        src,
        "if (not is_shared and not routed_l1b_initialized) {",
        "        DG_CLOCK(4);",
    )
    for head, acc in (
        (
            "comm::wait_for_block<kWorkspace>(buffer, rank_idx,\n",
            "is_linear1 ? dispatch_ticks : middle_ticks",
        ),
        (
            "comm::wait_for_block<kWorkspace>(buffer, rank_idx, layout::kCombineSent,\n",  # noqa: E501
            "ring_ticks",
        ),
    ):
        pos = src.index(head)
        call = src[pos : src.index(";", pos) + 1]
        src = replace(src, call, "{ DG_BEGIN; " + call + " DG_END(" + acc + "); }")
    wait = "asc_sync_block_wait(PIPE_S, kCleanupReadyID);"
    src = replace(
        src, wait, "DG_CLOCK(7);\n    " + wait + "\n    DG_CLOCK(8);\n    DG_FLUSH;"
    )
    src = signature(src, "DG_PARAM", "aiv1_epilogue_comm")
    src = change_call(src, "aiv1_epilogue_comm")
    if not traffic:
        return src
    for key, col in (("pull", 16), ("push", 24)):
        src = after(
            src,
            "++ " + key + ".pool_block_idx;",
            f"        DG_BLOCK({col}, {key}.pool_block_idx);",
        )
    return src


def kernel(src, name):
    src = signature(src, "DG_ARG", name + "_impl")
    if name == "async_attn_send":
        src = after(src, "const uint32_t core = block_idx;", "DG_START(0, core);")
        src = after(src, "asc_sync_inter_wait(PIPE_S, kPublished);", "DG_CLOCK(2);")
        return before(
            src,
            "}\n} // namespace deep_gemm::mega_moe::async_attn_send",
            "DG_CLOCK(1);",
        )
    if name == "async_attn_recv":
        src = after(
            src,
            "const auto core = static_cast<uint32_t>(block_idx);",
            "DG_MIX(1, core);",
        )
        src = after(
            src,
            "aic_gemm_pipeline<kA, false>(buffer, count, sym.rank_idx, weights, core);",
            "    DG_CLOCK(1);",
        )
        src = replace(
            src,
            "    wait_for_owner_writes(sym, slot, tag);\n    combine_reduce",
            "    DG_CLOCK(5);\n    wait_for_owner_writes(sym, slot, tag);\n    DG_CLOCK(6);\n    combine_reduce",  # noqa: E501
        )
        return after(
            src, "asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);", "DG_CLOCK(1);"
        )
    src = gemm(src)
    if name == "async_mega_ffn":
        src = after(
            src,
            "const auto core = static_cast<uint32_t>(block_idx);",
            "DG_MIX((step - 1) % 4, core);",
        )
        src = after(
            src,
            "const uint32_t selection = asc_load_dev(&ctl->lane);",
            "DG_CLOCK(2); DG_WRITE(3, selection); DG_WRITE(9, step);",
        )
        src = before(src, "// All AIV1s retire", "DG_CLOCK(5);")
        src = after(
            src,
            "aiv0_weight_pipeline<kF<CP>, false>(buffer, count, blocks, weights, core);",  # noqa: E501
            "    DG_CLOCK(5); DG_WRITE(14, blocks);",
        )
        src = after(
            src,
            "aic_gemm_pipeline<kF<CP>, false>(buffer, count, sym.rank_idx, weights, core, profile DG_PASS);",  # noqa: E501
            "    DG_CLOCK(1);",
        )
        return after(
            src, "asc_sync_block_arrive(PIPE_MTE3, kCleanupReadyID);", "DG_CLOCK(1);"
        )
    raise ValueError(name)


def generate(dst):
    changes = []

    def put(path, text):
        old = (ROOT / path).read_text() if (ROOT / path).is_file() else ""
        (dst / path).write_text(text)
        changes.extend(
            difflib.unified_diff(
                old.splitlines(True), text.splitlines(True), str(path), str(path)
            )
        )

    for d in ("csrc", "third-party", "afd_deep_gemm/include", "afd_deep_gemm/mega"):
        shutil.copytree(ROOT / d, dst / d)
    for f in ("setup.py", "env.sh", "afd_deep_gemm/__init__.py"):
        shutil.copy2(ROOT / f, dst / f)

    def read(path):
        return (ROOT / path).read_text()

    path = INCLUDE / "layout/async_capacity.hpp"
    put(path, replace(read(path), "kCapacity = 4096;", "kCapacity = 65536;"))
    path = Path("csrc/jit/jit.hpp")
    host = HOST
    put(path, "#include <torch/types.h>\n" + after(read(path), "public:", host))
    path = Path("csrc/python_api.cpp")
    put(path, after(read(path), "deep_gemm::config::register_apis(m);", API))
    put(INCLUDE / "probe_clock.hpp", read("probe_clock.hpp"))
    for name in FILES:
        path = Path("csrc/jit_kernels") / (name + ".hpp")
        put(path, launch(read(path), name.startswith("async_attn")))
        path = INCLUDE / (name + ".hpp")
        contents = kernel(read(path), name)
        put(path, "#include <deep_gemm/probe_clock.hpp>\n" + contents)
    (dst / "probe.patch").write_text("".join(changes))
