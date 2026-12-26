#!/usr/bin/env python3
"""Evaluate one active initiator with three remote peers. Python 3.10+, standard library."""

from pathlib import Path
import csv
import itertools
import math
import re
import sys
import json
import zipfile
from statistics import median, mean

names = {"AW": "AIV WRITE", "AR": "AIV READ", "CW": "CCU WRITE", "CR": "CCU READ"}
M = 2**20


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pct(rows, p):
    vals = sorted(rows)
    idx = (len(vals) - 1) * p
    lo = int(idx)
    return vals[lo] + (idx - lo) * (vals[math.ceil(idx)] - vals[lo])


def main(p):
    with zipfile.ZipFile(p) as z:
        data = []
        for r in range(4):
            d = json.loads(z.read(f"rank{r}.json"))
            assert all(x["root"] == r for x in d)
            data.extend(d)
        links = z.read("links.txt").decode(errors="replace")
    links = re.findall(r"LINK (aiv|ccu) (\d) (\d) (\d+) ([0-9a-f]+) ([0-9a-f]+)", links)
    ends = {(src, dst, k): (s, t) for k, src, dst, layer, s, t in links}
    directed = [
        (i, j)
        for i, j in itertools.permutations("0123", 2)
        if (i, j, "aiv") in ends and (i, j, "ccu") in ends
    ]
    print(
        "endpoint matches",
        sum(ends[i, j, "aiv"] == ends[i, j, "ccu"] for i, j in directed),
        "of",
        len(directed),
    )
    levels = sorted(set(d["n"] for d in data))
    sample_keys = ["root", "op", "n", "round", "reps", "sleep"]
    actual = {tuple(x[k] for k in sample_keys) for x in data}
    exp = set(itertools.product(range(4), names, levels, range(4), (1, 5), (4, 8)))
    assert actual == exp and len(actual) == len(data) and len(levels) == 8
    valid = []
    for x in data:
        assert (
            math.isclose(x["GBs"], 3 * x["n"] / (1e6 * x["ms"]))
            and 0 < x["ms"]
            and x["valid"] == (x["submit_ms"] < x["delay_ms"])
        )
        x["method"] = names[x["op"]]
        if x["valid"]:
            valid.append(x)
    write(p.parent / "samples.csv", data)
    print(
        "accepted",
        len(valid),
        "of",
        len(data),
        "max submit (ms)",
        max(x["submit_ms"] for x in data),
        "min delay (ms)",
        min(x["delay_ms"] for x in data),
    )
    summary = []
    detail = []
    for reps in (1, 5):
        print("reps", reps, "MiB/peer   AW     AR     CW     CR     AW/AR CW/CR")
        for n in levels:
            row = {"calls": reps, "MiB_per_peer": n / M, "bytes_per_initiator": n * 3}
            med = {}
            for op in names:
                sel = [
                    x
                    for x in valid
                    if x["n"] == n and x["op"] == op and x["reps"] == reps
                ]

                def gb(**kw):
                    return [
                        x["GBs"] for x in sel if all(x[k] == v for k, v in kw.items())
                    ]

                v = gb()
                per_root = [median(gb(root=r)) for r in range(4)]
                per_round = [median(gb(round=r)) for r in range(4)]
                med[op] = median(v)
                row[names[op] + " GB/s"] = round(med[op], 3)
                detail.append(
                    dict(
                        calls=reps,
                        MiB_per_peer=n / M,
                        method=names[op],
                        valid=len(sel),
                        p50_us=median(x["ms"] * 1000 for x in sel),
                        p50_GBs=med[op],
                        p05_GBs=pct(v, 0.05),
                        p95_GBs=pct(v, 0.95),
                        mean_GBs=mean(v),
                        GBs_4ms=median(gb(sleep=4)),
                        GBs_8ms=median(gb(sleep=8)),
                        round_spread_pct=100
                        * (max(per_round) - min(per_round))
                        / med[op],
                        **{f"A{i}_GBs": v for i, v in enumerate(per_root)},
                    )
                )
            for a, b in (("AW", "AR"), ("CW", "CR"), ("AR", "CR"), ("CW", "AW")):
                row[f"{a}/{b}"] = round(med[a] / med[b], 4)
            print(
                "%8.5g" % (n / M),
                *(f"{v:6.2f}" for v in med.values()),
                row["AW/AR"],
                row["CW/CR"],
            )
            summary.append(row)
    write(p.parent / "comparison.csv", summary)
    write(p.parent / "detail.csv", detail)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
