"""Compute 1:1 per-pair distributions and compare to measured 1:3 references."""

from __future__ import annotations
import csv
import json
import itertools
import math
import re
import sys
from collections import defaultdict
from statistics import median, mean, covariance, variance
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

M = 1 << 20
sizes = (M, 5406720, 16 * M, 43253760, 60 * M, 86507520, 120 * M, 240 * M)
methods = {"AW": "AIV WRITE", "AR": "AIV READ", "CW": "CCU WRITE", "CR": "CCU READ"}
pairs = list(itertools.permutations(range(4), 2))


def read(f):
    with f.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(f, rows):
    with f.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def quant(v, p):
    a = sorted(v)
    x = (len(a) - 1) * p
    i = int(x)
    return a[i] + (x - i) * (a[math.ceil(x)] - a[i])


def links(z, layer):
    link = z.read("links.txt").decode(errors="replace")
    ep = {}
    for k, i, j, ly, a, b in re.findall(
        r"LINK (aiv|ccu) (\d) (\d) (\d+) ([0-9a-f]+) ([0-9a-f]+)", link
    ):
        assert int(ly) == (layer if k == "ccu" else 1)
        ep[int(i), int(j), k] = (a, b)
    assert len(ep) == 24
    equal = 0
    for i, j in pairs:
        for k in ("aiv", "ccu"):
            assert ep[i, j, k] == ep[j, i, k][::-1]
        equal += ep[i, j, "aiv"] == ep[i, j, "ccu"]
    s = z.read("validation.txt").decode(errors="replace")
    passes = set(
        (int(i), int(j), op)
        for i, j, op in re.findall(r"SMOKE_OK (\d) (\d) ([AC][RW]) 1048576", s)
    )
    assert passes == {(i, j, m) for i, j in pairs for m in methods}, len(passes)
    print(
        "CCU layer",
        layer,
        "endpoint matches",
        equal,
        "/ 12, single transfer checks",
        len(passes),
        "/ 48",
    )
    return ep


def inspect(z, layer):
    data = []
    for r in range(4):
        rs = json.loads(z.read(f"rank{r}.json"))
        assert all(x["root"] == r and x["layer"] == layer for x in rs)
        data.extend(rs)
    keys = ("root", "peer", "op", "n", "round", "reps", "sleep")
    exp = {
        (i, j, *k)
        for i, j in pairs
        for k in itertools.product(methods, sizes, range(4), (1, 5), (4, 8))
    }
    assert len(data) == len(exp) and {tuple(x[k] for k in keys) for x in data} == exp
    for x in data:
        assert x["band"] == (x["peer"] - x["root"] - 1) % 4
        assert x["ms"] > 0 and math.isclose(x["GBs"], x["n"] / 1e6 / x["ms"])
        assert x["valid"] == (x["submit_ms"] < x["delay_ms"])
    valid = [x for x in data if x["valid"]]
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
    return data, valid


def report(base):
    summary = []
    groups = []
    detail = []
    fits = []
    samples = []
    fingerprints = []
    with ZipFile(base / "one.zip") as allz:
        for layer in (0, 1):
            with ZipFile(BytesIO(allz.read("layer%d.zip" % layer))) as z:
                fingerprints.append(links(z, layer))
                raw, valid = inspect(z, layer)
                samples.extend(raw)
            data = defaultdict(list)
            for x in valid:
                data[x["n"], x["reps"], x["op"]].append(x)
            ref = read(base / ("fan3_layer%d.csv" % layer))
            ref_gbs = {
                (
                    int(float(x["MiB_per_peer"]) * M),
                    int(x["calls"]),
                    x["method"],
                ): float(x["p50_GBs"])
                for x in ref
            }
            for reps in (1, 5):
                print("CCU layer", layer, "calls", reps, "MiB  AW  AR  CW  CR")
                for n in sizes:
                    row = dict(ccu_layer=layer, calls=reps, MiB=n / M)
                    for op, label in methods.items():
                        seg = data[n, reps, op]

                        def vals(**kw):
                            return [
                                x["GBs"]
                                for x in seg
                                if all(x[k] == v for k, v in kw.items())
                            ]

                        speeds = vals()
                        g = median(speeds)
                        old = ref_gbs[n, reps, label]
                        row[op] = g
                        ps = []
                        for i, j in pairs:
                            sub = vals(root=i, peer=j)
                            assert len(sub) >= 6, (i, j, layer, n, op, len(sub))
                            ps.append(median(sub))
                            detail.append(
                                dict(
                                    ccu_layer=layer,
                                    calls=reps,
                                    MiB=n / M,
                                    method=label,
                                    initiator=i,
                                    peer=j,
                                    valid=len(sub),
                                    GBs=median(sub),
                                    p05=quant(sub, 0.05),
                                    p95=quant(sub, 0.95),
                                    us=median(
                                        [
                                            x["ms"] * 1e3
                                            for x in seg
                                            if x["root"] == i and x["peer"] == j
                                        ]
                                    ),
                                )
                            )
                        rounds = [median(vals(round=k)) for k in range(4)]
                        groups.append(
                            dict(
                                ccu_layer=layer,
                                calls=reps,
                                MiB=n / M,
                                method=label,
                                valid=len(seg),
                                p50_us=median(x["ms"] * 1000 for x in seg),
                                p50_GBs=g,
                                p05_GBs=quant(speeds, 0.05),
                                p95_GBs=quant(speeds, 0.95),
                                min_pair=min(ps),
                                max_pair=max(ps),
                                delay4=median(vals(sleep=4)),
                                delay8=median(vals(sleep=8)),
                                round_spread_pct=100 * (max(rounds) - min(rounds)) / g,
                                fan3_GBs=old,
                                fan3_ratio=old / g,
                            )
                        )
                    summary.append(row)
                    print(f"{n / M:8.5f}", *(f"{row[k]:8.3f}" for k in methods))
                for op, label in methods.items():
                    mb = [n / 1e6 for n in sizes]
                    us = [
                        median(x["ms"] * 1e3 for x in data[n, reps, op]) for n in sizes
                    ]
                    slope = covariance(mb, us) / variance(mb)
                    c = mean(us) - slope * mean(mb)
                    fits.append(
                        dict(
                            ccu_layer=layer,
                            calls=reps,
                            method=label,
                            slope_GBs=1000 / slope,
                            fixed_us=c,
                            max_error_us=max(
                                abs(y - slope * x - c) for x, y in zip(mb, us)
                            ),
                        )
                    )
    for layer, ep in enumerate(fingerprints):
        print(
            "AIV fingerprint matches first 1:1 run",
            sum(ep[i, j, "aiv"] == fingerprints[0][i, j, "aiv"] for i, j in pairs),
        )
    for f, rows in [
        ("summary", summary),
        ("by_pair", detail),
        ("details", groups),
        ("samples", samples),
        ("fits", fits),
    ]:
        write(base / (f + ".csv"), rows)
    for layer in (0, 1):
        for r in groups:
            if r["ccu_layer"] == layer and r["calls"] == 1 and r["MiB"] == 240:
                print(
                    layer,
                    r["method"],
                    "1:1/1:3/minPair/maxPair/ratio",
                    *(
                        round(r[q], 4)
                        for q in (
                            "p50_GBs",
                            "fan3_GBs",
                            "min_pair",
                            "max_pair",
                            "fan3_ratio",
                        )
                    ),
                )


if __name__ == "__main__":
    report(
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    )
