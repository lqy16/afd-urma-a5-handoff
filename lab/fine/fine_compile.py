# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Compile all selected kernels offline, including the controls."""

import hashlib
import json
import sys
from pathlib import Path

import afd_deep_gemm as dg
import torch


def compile_mode(mode):
    objects = {}
    for level in (0, 3, 4):
        dg._C._probe(level, 0, None)
        outputs = dg.precompile_async(arch=3510, attn_ranks_per_dp=int(mode[-1]))
        for name, directory in outputs.items():
            binary = (directory / "kernel.o").read_bytes()
            assert binary[:4] == b"\x7fELF"
            objects[f"{level}/{name}"] = {
                "path": directory.name,
                "sha256": hashlib.sha256(binary).hexdigest(),
            }
        print("ELF_OK", mode, level, flush=True)
    assert not torch.npu.is_initialized()
    Path(f"{mode}.json").write_text(json.dumps(objects, indent=2))


if __name__ == "__main__":
    compile_mode(sys.argv[1])
