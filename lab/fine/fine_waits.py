# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Extract individual wait sites from the low-impact all-core capture."""

import argparse
import csv
import gzip
import io
import lzma
from pathlib import Path

import numpy as np
from fine_pack import decode, require

WAIT_TYPES = {2: "dispatch", 3: "linear1_ready", 4: "ring_reuse"}
PHASES = ("", "Linear1", "Linear2", "Shared1", "Shared2")


def extract(source, out):
    out.mkdir(exist_ok=True, parents=True)
    with (
        np.load(
            io.BytesIO(lzma.decompress(source.read_bytes())), allow_pickle=False
        ) as z,
        gzip.open(out / "waits.csv.gz", "wt", encoding="utf-8", newline="") as target,
        open(out / "wait_summary.csv", "w", encoding="utf-8", newline="") as f,
    ):
        w = csv.writer(target)
        w.writerow(
            [
                "mode",
                "T",
                "call",
                "cube",
                "wait",
                "phase",
                "M",
                "N",
                "expert",
                "ring_slot",
                "start_ns",
                "end_ns",
                "duration_ns",
            ]
        )
        agg = csv.writer(f)
        agg.writerow(
            [
                "mode",
                "T",
                "call",
                "span_us",
                "wait",
                "intervals",
                "mean_per_core_us",
                "pct_of_span",
                "p50_us",
                "p95_us",
                "max_us",
                "max_cube",
                "max_M",
                "max_N",
                "max_begin_us",
                "max_end_us",
            ]
        )
        for label in sorted(k for k in z.files if k.endswith("_h")):
            mode, n, call = label[:-2].split("_")
            if call == "send":
                continue
            headers, lanes = decode(z, label[:-1])
            require(len(lanes) == 96, "use L3 for the all-core report")
            t0 = int(headers[:, 0].min())
            span = int(headers[:, 1].max()) - t0
            for c, name in WAIT_TYPES.items():
                samples = []
                for lane in range(32):
                    events = lanes[lane]
                    raw = events[(events[:, 0] & 255) == c]
                    total = 0
                    for code, start, end in raw.tolist():
                        phase = PHASES[code >> 8 & 15]
                        m = code >> 12 & 4095
                        nb = code >> 24 & 255
                        local = code >> 32 & 255
                        slot = code >> 48 & 255
                        total += end - start
                        samples.append((end - start, lane, m, nb, start - t0, end - t0))
                        w.writerow(
                            [
                                mode,
                                n,
                                call,
                                lane,
                                name,
                                phase,
                                m,
                                nb,
                                local if local != 255 else "",
                                slot,
                                start - t0,
                                end - t0,
                                end - start,
                            ]
                        )
                    require(total == headers[lane, 8 + c], (label, lane, c))
                if samples:
                    length, core, m, nb, start, end = max(samples)
                    durations = np.array([r[0] for r in samples])
                    mean = float(durations.sum()) / 32
                    mid, tail = np.percentile(durations, [50, 95]) / 1000
                    agg.writerow(
                        [
                            mode,
                            n,
                            call,
                            span / 1000,
                            name,
                            len(samples),
                            round(mean / 1000, 6),
                            round(mean * 100 / span, 5),
                            round(mid, 5),
                            round(tail, 5),
                            length / 1000,
                            core,
                            m,
                            nb,
                            start / 1000,
                            end / 1000,
                        ]
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    extract(args.source, args.out)
