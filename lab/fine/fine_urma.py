# SPDX-License-Identifier: Apache-2.0
"""Check URMA checkpoint endpoints and write per-core L3 accounting."""

import argparse
import csv
import io
import lzma
from pathlib import Path

import numpy as np
from fine_pack import decode, require


def overlaps(spans, windows):
    # Both sets individually disjoint and ordered, all on one AIV1 clock.
    total = first = 0
    for a, b in spans:
        while first < len(windows) and windows[first][1] <= a:
            first += 1
        j = first
        while j < len(windows) and windows[j][0] < b:
            total += max(0, min(b, windows[j][1]) - max(a, windows[j][0]))
            j += 1
    return total


def analyze(z, prefix):
    mode, rows, frame = prefix.split("_")
    cp = int(mode[-1])
    hdr, lanes = decode(z, prefix + "_")
    require(len(lanes) == 96 and np.all(hdr[:, 3] == 0), prefix)
    require(len(set(hdr[:, 9].tolist())) == 1, "inconsistent FFN serial")
    lo = int(hdr[:, 0].min())
    span = int(hdr[:, 1].max()) - lo
    for core in range(32):
        records = lanes[core + 64].tolist()
        submits = [(k, a, b) for k, a, b in records if k & 255 == 64]
        cq = [(k, a, b) for k, a, b in records if k & 255 == 65]
        tasks = [(k, a, b) for k, a, b in records if 6 <= k & 255 <= 9 or k & 255 == 64]
        require(
            all(x[2] <= y[1] for x, y in zip(tasks, tasks[1:], strict=False)),
            "AIV1 overlap",
        )
        require(len(submits) == int(hdr[32 + core, 14]), "block count")
        require(
            [k >> 12 & 4095 for k, _, _ in submits] == list(range(len(submits))),
            "block sequence",
        )
        expected = [(k >> 12 & 4095, b) for k, _, b in submits if k >> 56]
        require(expected == [(k >> 12 & 4095, a) for k, a, _ in cq], "checkpoint start")
        require(
            all(x[2] <= y[1] for x, y in zip(cq, cq[1:], strict=False)), "CQ overlap"
        )
        windows = [(a, b) for _, a, b in cq]
        other = [(a, b) for k, a, b in tasks if k & 255 in (6, 7, 8)]

        def cost(*kinds, records=records):
            return sum(b - a for k, a, b in records if k & 255 in kinds) / 1000

        yield dict(
            mode=mode,
            rows=int(rows),
            rank=4,
            frame=frame,
            dp=0,
            core=core,
            routes_per_F=int(rows) * 6 * cp // 4,
            serial=int(hdr[0, 9]),
            span_us=span / 1000,
            dispatch_wait_us=int(hdr[core, 10]) / 1000,
            linear1_wait_us=int(hdr[core, 11]) / 1000,
            ring_wait_us=int(hdr[core, 12]) / 1000,
            cleanup_us=(int(hdr[core, 8]) - int(hdr[core, 7])) / 1000,
            pull_us=cost(8),
            epilogue_us=cost(6, 7),
            prepare_us=cost(9),
            submit_us=cost(64),
            checkpoints=len(cq),
            outstanding_us=cost(65),
            overlap_pull_epilogue_us=overlaps(other, windows) / 1000,
            owner_drain_us=cost(66),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    with np.load(
        io.BytesIO(lzma.decompress(args.archive.read_bytes())), allow_pickle=False
    ) as z:
        rows = [
            r
            for mode in ("cp1", "cp2", "cp4")
            for n in (4096, 32768)
            for r in analyze(z, f"{mode}_{n}_f0")
        ]
    require(len(rows) == 192, "incomplete sample")
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "cores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
