# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Recompute cost and perturbation and cross-check DG sweeps using only stdlib."""

import argparse
import csv
import io
import json
import math
import statistics as st
import zipfile
from collections import defaultdict
from pathlib import Path


def require(condition, info):
    if not condition:
        raise ValueError(info)


def write(path, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields))
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            )


def p95(xs):
    return sorted(xs)[math.ceil(0.95 * len(xs)) - 1]


def grouped(rows, fields):
    grouped_rows = defaultdict(list)
    for row in rows:
        grouped_rows[tuple(row[k] for k in fields)].append(row)
    for group, items in grouped_rows.items():
        yield dict(zip(fields, group, strict=True)), items


MODES = ("cp4", "cp2", "cp1")
LEVELS = (0, 3, 4)


def read(path):
    with zipfile.ZipFile(path) as z:
        return {
            Path(k).stem: json.loads(z.read(k))
            for k in z.namelist()
            if "-" in k and k.endswith(".json") and "/" not in k
        }


def verify(data, previous):
    require(set(data) == {f"{mode}-{r}" for mode in MODES for r in range(8)}, "modes")
    matched = 0
    for key, record in data.items():
        mode, rank = record["mode"], record["rank"]
        require(key == f"{mode}-{rank}", key)
        require(
            record["transport"] == "urma"
            and record["order"] == "interleaved"
            and record["merge_capacity"] == 1
            and record["slot"] == 0,
            key,
        )
        require(record["weights"] == data[f"cp4-{rank}"]["weights"], (key, "weights"))
        require(set(record["series"]) == {"4096", "32768"}, key)
        if previous:
            require(previous[key]["weights"] == record["weights"], (key, "weights"))
        for n, d in record["series"].items():
            if mode.startswith("cp") and rank >= 4:
                continue
            src = f"ep4-{rank % 4}"
            if previous:
                old = previous[src]["series"][n]
                slot = str(rank // 4)
                require(
                    d["inputs"] == old["inputs"][slot]
                    and d["sample"] == old["outputs"][slot],
                    (key, n, "origin"),
                )
            if mode != "cp4" and rank < 4:
                ref = data[f"cp4-{rank}"]["series"][n]
                require(
                    (d["inputs"], d["output"]) == (ref["inputs"], ref["output"]),
                    (key, n, "full"),
                )
                matched += 1
    return matched


def trials(data):
    result = []
    for mode in MODES:
        if f"{mode}-0" not in data:
            continue
        sync = mode.startswith("ep")
        size = int(mode[-1]) if sync else 8
        inputs = size if sync else 4
        groups = 1 if sync else 4 // int(mode[-1])
        cases = [data[f"{mode}-{r}"]["series"] for r in range(size)]
        for n in cases[0]:
            for steps in zip(*(d[n]["events"] for d in cases), strict=True):
                require(all(x[:4] == steps[0][:4] for x in steps), mode)
                r, lvl, i, t = steps[0][:4]
                stages = defaultdict(list)
                for *_, items in steps:
                    for label, vals in items.items():
                        stages[label].append(vals)
                require(
                    set(stages) == ({"sync"} if sync else {"send", "ffn", "recv"}), mode
                )
                d = dict(
                    mode=mode,
                    T=int(n),
                    round=r,
                    level=lvl,
                    trial=i,
                    delay=t,
                    valid=1,
                    routes_per_call=int(n) * 6 // groups,
                )
                for stage, samples in stages.items():
                    require(len(samples) == inputs, stage)
                    if any(submit >= delay for ms, delay, submit in samples):
                        d["valid"] = 0
                    d[stage] = st.mean(ms for ms, _, _ in samples)
                    d[stage + "_max"] = max(ms for ms, _, _ in samples)
                d["call_ms"] = d["sync"] if sync else d["ffn"] / groups
                d["ms"] = sum(d[k] for k in stages)
                d["card_ns_route"] = d["ms"] * 1e6 / (int(n) * 6)
                d["call_ns_route"] = d["call_ms"] * 1e6 / d["routes_per_call"]
                result.append(d)
    return result


def aggregate(steps):
    out = []
    for key, items in grouped(steps, ("mode", "T")):
        base = None
        for level in LEVELS:
            group = [x for x in items if x["level"] == level]
            valid = [x for x in group if x["valid"]]
            require(valid, (key, level))
            row = dict(
                **key,
                level=level,
                kept=len(valid),
                dropped=len(group) - len(valid),
                routes_per_call=valid[0]["routes_per_call"],
            )
            for name in (
                "sync",
                "ffn",
                "send",
                "recv",
                "call_ms",
                "ms",
                "card_ns_route",
                "call_ns_route",
            ):
                if name in valid[0]:
                    row[name] = st.mean(e[name] for e in valid)
            row.update(
                p50=st.median(e["ms"] for e in valid), p95=p95([e["ms"] for e in valid])
            )
            for k in ("round", "delay"):
                means = [
                    st.mean(e["ms"] for e in part) for _, part in grouped(valid, (k,))
                ]
                row[k + "_range_pct"] = 100 * (max(means) - min(means)) / row["ms"]
            if not level:
                base = row
            for metric in ("ms", "call_ms"):
                row[metric + "_delta_pct"] = 100 * (row[metric] / base[metric] - 1)
            out.append(row)
    return out


def check_captures(calls, data):
    """Use whole groups only to compare back-to-back FFNs with their one event."""
    traces = []
    for key, items in grouped(calls, ("mode", "rank", "rows", "level")):
        n = key["rows"]
        d = data[key["mode"] + "-" + key["rank"]]["series"][n]
        level = int(key["level"])
        (cut,) = [c for c in d["captures"] if c["level"] == level]
        (ev,) = [
            e for e in d["events"] if e[:3] == [cut["round"], level, cut["sample"]]
        ]
        for label, obs in ev[-1].items():
            group = sorted(
                [
                    x
                    for x in items
                    if x["call"] == label
                    or (label == "ffn" and x["call"].startswith("f"))
                ],
                key=lambda x: int(x["begin"]),
            )
            groups = 4 // int(key["mode"][-1]) if label == "ffn" else 1
            require(len(group) == groups, (key, label))
            if label == "ffn":
                require(
                    [int(x["lane"]) for x in group] == list(range(0, groups * 2, 2)),
                    key,
                )
            span = (int(group[-1]["end"]) - int(group[0]["begin"])) / 1e6
            residual = obs[0] - span
            require(abs(residual) < 0.05, (key, residual))
            traces.append(
                dict(
                    **key,
                    stage=label,
                    span_ms=span,
                    event_ms=obs[0],
                    residual_us=residual * 1e3,
                )
            )
    return traces


def main(args):
    data = read(args.archive)
    matches = verify(data, read(args.previous) if args.previous else None)
    records = trials(data)
    require(matches == 16, matches)
    summary = aggregate(records)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "trials.csv", records)
    write(args.out / "summary.csv", summary)
    with zipfile.ZipFile(args.archive) as z:
        if "calls.csv" in z.namelist():
            calls = list(csv.DictReader(io.StringIO(z.read("calls.csv").decode())))
            traces = check_captures(calls, data)
            write(args.out / "calls.csv", calls)
            write(args.out / "residuals.csv", traces)
            print(
                "Kernels",
                len(calls),
                "records",
                sum(int(x["entries"]) for x in calls),
                "max event delta us",
                round(max(abs(x["residual_us"]) for x in traces), 4),
            )
    print(
        "Verified",
        matches,
        "full matches vs CP4, historical",
        bool(args.previous),
        "publications",
        len(records),
        "late",
        sum(1 - x["valid"] for x in records),
    )
    print("mode T  routes/call  untraced_ms/call  ns_per_route  L3/L4_call_delta_pct")
    for key, items in grouped(summary, ("mode", "T")):
        base = items[0]
        print(
            key["mode"],
            key["T"],
            base["routes_per_call"],
            round(base["call_ms"], 4),
            round(base["card_ns_route"], 2),
            *(round(i["call_ms_delta_pct"], 2) for i in items[1:]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
