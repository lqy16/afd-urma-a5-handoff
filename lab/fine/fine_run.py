# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Delayed DG runs. Save one complete publication per trace level, per rank."""

import argparse
import importlib
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from compare import check, digest
from compare_equal import HIDDEN, SLOTS, TOPK, fill, sync
from sweep_bs import TICKS, SplitSweep, snapshot

LANES = 384
NORMAL = 16384
DEEP = 524288
SIZE = LANES * 33 + 3 * (LANES * NORMAL + 12 * DEEP)
LEVELS = (0, 3, 4)


class SplitProbe(SplitSweep):
    def prepare_case(self, n):
        self.rows = n
        if self.a:
            self.y = torch.empty((n, HIDDEN), dtype=torch.bfloat16, device="npu")
            self.outputs = [self.y]
            return fill(tuple(x[:n] for x in self.ep.inputs(0)), self.seed, n, 0)
        self.y = None
        return None

    def once(self, ticks, check_routes=False):
        record = self.staged(1, ticks, check_routes)
        if check_routes and not self.a:
            actual = self.claims[0].cpu().tolist()
            expected = [
                [
                    self.gens[0],
                    d * SLOTS,
                    0,
                    self.cp * self.rows,
                    self.rows * TOPK // self.groups,
                ]
                for d in range(self.groups)
            ]
            check(sorted(actual) == expected, f"claim mismatch {actual} vs {expected}")
        return {
            k: [v["ms"][0], v["sleep_ms"], (v["submitted"] - v["before"]) / 1e6]
            for k, v in record.items()
        }


def extract(storage, bench, cp, level):
    """Retrieve used records. The unpadded archive keeps absolute start/end cycles."""
    host = storage.cpu().numpy().view(np.uint64)
    hdr = host[: LANES * 32].reshape(LANES, 32)
    lengths = host[LANES * 32 : LANES * 33]
    events = host[LANES * 33 :].reshape(-1, 3)
    if bench.a:
        names = [("send", 0, 64), ("recv", 1, 96)]
    else:
        names = [
            (f"f{i}", (bench.serial - bench.groups + i) % 4, 96)
            for i in range(bench.groups)
        ]
    result = {}
    for name, frame, nr in names:
        base = frame * 96
        headers = hdr[base : base + nr].copy()
        check(bool(np.all(headers[:, 1] > headers[:, 0])), "empty lane")
        if name.startswith("f"):
            check(
                bool(np.all(headers[:, 3] == int(name[1:]) * 2)), f"wrong lane {name}"
            )
        starts = [0]
        items = []
        for row in range(base, base + nr):
            count = int(lengths[row])
            detailed = level == 4 and row % 32 == 0
            index = LANES * NORMAL + (row // 32) * DEEP if detailed else row * NORMAL
            check(
                count <= (DEEP if detailed else NORMAL),
                f"overflow {name} {row} {count}",
            )
            recs = events[index : index + count]
            check(bool(np.all(recs[:, 2] >= recs[:, 1])), f"reversed markers {row}")
            if count:
                check(
                    int(recs[:, 1].min()) >= int(hdr[row, 0])
                    and int(recs[:, 2].max()) <= int(hdr[row, 1]),
                    f"clock range {row}",
                )
            if row - base < 32 and name != "send":
                for c in range(3):
                    val = recs[recs[:, 0] & 255 == c + 2]
                    check(
                        int((val[:, 2] - val[:, 1]).sum()) == int(hdr[row, 10 + c]),
                        f"wait checksum {row} {c}",
                    )
            items.append(recs)
            starts.append(starts[-1] + count)
        result[name + "_h"] = headers
        result[name + "_i"] = np.array(starts, dtype=np.int64)
        result[name + "_e"] = np.concatenate(items)
    return result


def measure(args, bench, dg, storage, n, cp):
    data = dict(inputs=bench.prepare_case(n), events=[], captures=[])
    sync()
    dg._C._probe(0, 0, None)
    bench.once(TICKS[1], True)
    if bench.y is not None:
        ref = bench.y.clone()
        data["output"] = digest((ref,))
        data["sample"] = snapshot(ref)
    sync()
    for r in range(args.rounds):
        for level in LEVELS if r % 2 == 0 else LEVELS[::-1]:
            buf = storage
            if bench.y is not None:
                bench.y.fill_(float("nan"))
            dg._C._probe(level, 0, buf if level else None)
            sync()
            bench.once(TICKS[1], True)
            sync()
            capture = level >= 3 and r == args.rounds // 2
            for k in range(args.repeat):
                if capture and k == args.repeat - 1:
                    storage[: LANES * 33].zero_()
                    sync()
                ticks = TICKS[(r + k) % 2]
                item = bench.once(ticks)
                data["events"].append([r, level, k, ticks, item])
            if bench.y is not None:
                check(
                    torch.equal(bench.y.view(torch.int16), ref.view(torch.int16)),
                    f"BF16 mismatch {args.mode} {n} {level} {r}",
                )
            if capture:
                raw = extract(storage, bench, cp, level)
                file = f"{args.mode}_{n}_r{bench.rank}_L{level}.npz"
                np.savez(args.run / file, **raw)
                data["captures"].append(dict(file=file, round=r, level=level, sample=k))
            sync()
    dg._C._probe(0, 0, None)
    return data


def main(args):
    import torch_npu  # noqa: F401

    rank = int(os.environ["LOCAL_RANK"])
    cp = int(args.mode[-1])
    world = 8
    check(int(os.environ["WORLD_SIZE"]) == world, "world")
    torch.npu.set_device(rank)
    sys.path.insert(0, str(args.build))
    dg = importlib.import_module("afd_deep_gemm")
    check(
        Path(dg._C.__file__).resolve().parent == args.build / "afd_deep_gemm",
        "wrong extension",
    )
    dist.init_process_group(
        "hccl", device_id=torch.device("npu", rank), timeout=timedelta(seconds=360)
    )
    try:
        dist.all_reduce(torch.ones(1, device="npu"))
        sync()
        check(dg._C._async_merge_capacity == 1, "single logical DP only")
        bench = SplitProbe(dg, rank, cp)
        endpoint = bench.case.buf
        check(endpoint.combine_transport == "urma" and endpoint.source_order == "interleaved"
              and not endpoint.ffn_profile, "unexpected kernel path")
        if cp == 1 and not bench.a:
            bench.ep.set_merge_limit(1)
        if not rank:
            print("NOVA_URMA", args.mode, "interleaved single-DP capacity", dg._C._async_dims[3])
        bench.seed = rank
        buf = torch.zeros(SIZE, dtype=torch.int64, device="npu")
        report = dict(mode=args.mode, rank=rank, weights=bench.weights, series={},
                      transport=endpoint.combine_transport, order=endpoint.source_order,
                      merge_capacity=dg._C._async_merge_capacity,
                      groups=bench.groups, slot=0)
        for n in args.rows:
            if not rank:
                print("START_CASE", args.mode, n, flush=True)
            report["series"][n] = measure(args, bench, dg, buf, n, cp)
            target = args.run / f"{args.mode}-{rank}.json"
            target.write_text(json.dumps(report, separators=(",", ":")))
            sync()
            if not rank:
                print("PASS_CASE", args.mode, n, flush=True)
        bench.case.buf.finish()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["cp4", "cp2", "cp1"])
    parser.add_argument("run", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument(
        "--rows", nargs="+", type=int, default=[4096, 32768]
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=6)
    options = parser.parse_args()
    check(
        set(options.rows) <= {4096, 32768}
        and options.rounds > 0
        and options.repeat > 0
        and options.repeat % 2 == 0,
        "benchmark settings",
    )
    main(options)
