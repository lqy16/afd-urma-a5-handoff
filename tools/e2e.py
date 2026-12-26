"""Validate a completed VA035 run or a compact handoff record. Standard library only."""

import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

PHASES = ("layers_0_19", "layers_20_39")


def require(val, reason):
    if not val:
        raise ValueError(reason)


def read(path):
    return json.loads(Path(path).read_text())


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(record, separators=(",", ":")) + "\n")
    temp.replace(path)


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def distinct(receipts, sizes, lo, hi, n):
    """Index only live tickets, retaining the actual claim boundaries."""
    rows = [row for row in receipts if row[0]]
    require(sum(sizes) == len(rows) and 0 <= lo < hi <= len(rows), "F receipt interval")
    pos = 0
    hist = [Counter(), Counter()]
    for size in sizes:
        end = pos + size
        require(
            0 < size <= 8 and not (pos < lo < end or pos < hi < end),
            "claim crosses phase",
        )
        if lo <= pos < end <= hi:
            batch = rows[pos:end]
            layer = batch[0][2]
            slots = {t[1] for t in batch}
            require(
                0 <= layer < 40
                and all(
                    t[2] == layer
                    and t[3] == (n if layer < 20 else 128)
                    and 0 <= t[1] < 8
                    for t in batch
                ),
                "claim layer, shape or slot",
            )
            require(len(slots) == size, "duplicate logical slot")
            hist[int(layer >= 20)][size, len({x // 2 for x in slots})] += 1
        pos = end
    return [[[w, d, count] for (w, d), count in sorted(h.items())] for h in hist]


def capture(run, case, n, limit):
    s = read(run / "summary.json")
    native = case == "native"
    count = 8 if native else 4
    ranks = []
    for i in range(count):
        a = read(run / f"A{i}.json")
        ranks.append(dict(config=a["config"], steady=a["steady"]))
    hist = {}
    if not native:
        lo, hi = [
            sum(r["steady"][k] for r in ranks) for k in ("first_task", "end_task")
        ]
        require(hi - lo == 38400, "120 batches x 4 DPs x 2 slots x 40 layers")
        for f in range(4):
            worker = read(run / f"F{f}.json")
            require(worker["rank"] == f, "F rank")
            for j, h in enumerate(
                distinct(worker["receipts"], worker["claim_sizes"], lo, hi, n)
            ):
                hist[f"{f}-{j}"] = h
        require(
            read(run.parent / "calibration.json")["signature"] == s["signature"],
            "stale calibration",
        )
        if case == "four":
            require(
                (run / "A.log").read_text(errors="replace").count("RETURN_ARMED") >= 4,
                "ShardReturn not armed",
            )
    return dict(T=n, case=case, limit=limit, summary=s, ranks=ranks, hist=hist)


def widths(record):
    s, hist, limit = record["summary"], record["hist"], record["limit"]
    merged = [Counter(), Counter()]
    require(len(s["steady_merge"]) == 4 and len(hist) == 8, "F coverage")
    for f, stats in enumerate(s["steady_merge"]):
        for j, key in enumerate(PHASES):
            c = Counter()
            for w, d, v in hist[f"{f}-{j}"]:
                require(
                    1 <= d <= min(4, w) and w <= min(limit, d * 2) and v > 0,
                    "width outside configured limit",
                )
                c[w, d] += v
            b = stats[key]
            require(
                sum(c.values()) == b["claims"]
                and sum(w * v for (w, d), v in c.items()) == b["tickets"] == 19200,
                "steady layer ticket count",
            )
            by = Counter()
            for (w, d), v in c.items():
                by[w] += v
            require(
                by == Counter({int(k): v for k, v in b["by_width"].items()}),
                "claim counts",
            )
            require(
                sum(v for (w, d), v in c.items() if d > 1) == b["cross_dp"],
                "cross DP mismatch",
            )
            require(
                sum(v for (w, d), v in c.items() if w > d) == b["same_dp_both_slots"],
                "slot count mismatch",
            )
            merged[j].update(c)
    out = []
    for key, c in zip(("all", *PHASES), (merged[0] + merged[1], *merged), strict=True):
        claims = sum(c.values())
        tickets = sum(w * v for (w, d), v in c.items())
        dps = sum(d * v for (w, d), v in c.items())
        cross = sum(v for (w, d), v in c.items() if d > 1)
        out.append(
            dict(
                T=record["T"],
                case=record["case"],
                limit=limit,
                phase=key,
                claims=claims,
                tickets=tickets,
                width=tickets / claims,
                distinct_dp=dps / claims,
                cross_fraction=cross / claims,
                max_width=max(w for w, d in c),
            )
        )
    return out


def validate(x):
    n, case, limit = x["T"], x["case"], x["limit"]
    native = case == "native"
    require(case in ("base", "four", "native") and n in (4096, 32768), "case")
    require(limit in ((0,) if native else (1, 8)), "limit")
    s = x["summary"]
    require(s["mode"] == ("native-benchmark" if native else "benchmark"), "mode")
    ranks = x["ranks"]
    width, batch = (8, 1) if native else (4, 2)
    lo, hi = s["common_ns"]
    require(
        lo < hi and len(s["completed"]) == width and min(s["completed"]) >= 100 * batch,
        "common interval",
    )
    if ranks:
        require(
            len(ranks) == width
            and s["workload"]
            == dict(mbt=batch * n, lengths=[n] * width, batches=[batch] * width),
            "workload",
        )
        ts = []
        for r in ranks:
            c = r["config"]
            require(
                c["dp"] == width
                and c["dbo"] == (not native)
                and c["slots"] == 2 * batch
                and c["depth"] == 2,
                "role cfg",
            )
            require(
                c["mbt"] == c["budget"] == n * batch
                and c["max_model_len"] == max(16384, n + 128),
                "budget/context",
            )
            require(
                all(
                    c[k]
                    for k in (
                        "force",
                        "engram",
                        "chunked",
                        "bounded",
                        "async_scheduling",
                    )
                ),
                "perf flags",
            )
            b = r["steady"]
            require(b["batch_size"] == batch and b["input_len"] == n, "requests")
            done = b["completed_ns"]
            require(len(done) == batch * 120 and done == sorted(done), "completions")
            ts.append(done)
            calls = [v for v in b["calls"] if v["tokens"]]
            require(
                len(calls) == 120
                and all(
                    v["tokens"] == batch * n and v["rows"] == [n] * batch for v in calls
                ),
                "real forwards",
            )
        require(
            (lo, hi) == (max(t[0] for t in ts), min(t[-1] for t in ts)),
            "completion timestamp bounds",
        )
        require(
            s["completed"] == [sum(lo < t <= hi for t in tt) for tt in ts],
            "per-DP completed",
        )
        wall = max(r["steady"]["end_ns"] for r in ranks) - min(
            r["steady"]["start_ns"] for r in ranks
        )
        require(
            math.isclose(s["including_drain_tps"], 960 * n * 1e9 / wall), "drain rate"
        )
    else:
        require(native and n == 4096, "missing rank data")
    tokens = sum(s["completed"]) * n
    tps = tokens * 1e9 / (hi - lo)
    require(
        tokens == s["completed_tokens"]
        and math.isclose(tps, s["input_tps"])
        and math.isclose(tps / 8, s["per_card"]),
        "tps",
    )
    groups = []
    if not native:
        require(
            s["merge_limit"] == limit
            and s["source_order"] == "interleaved"
            and s["combine_transport"] == "urma",
            "operator options",
        )
        spec = s["dg_build"]
        expected = 8192 if case == "base" and n == 4096 else 65536
        require(
            spec["max_mbt"] == expected
            and spec["rows_per_slot"] == expected // 2
            and spec["merge_capacity"] == 8
            and spec["combine_transport"] == "urma",
            "build",
        )
        require(not spec["ffn_profile"], "FFN counters were enabled")
        require(
            s["steady_routes_per_F"] == [120 * 2 * 20 * (n + 128) * 6] * 4,
            "route accounting",
        )
        groups = widths(x)
    lat = s["dp_latency"]
    require(len(lat) == width and all(r["forwards"] == 120 for r in lat), "DP samples")
    overview = dict(
        T=n,
        case=case,
        limit=limit,
        input_tps=tps,
        per_card=tps / 8,
        including_drain_tps=s["including_drain_tps"],
        completed=sum(s["completed"]),
        width=groups[0]["width"] if groups else "",
        distinct_dp=groups[0]["distinct_dp"] if groups else "",
        forward_ms=median(v["forward_ms"]["p50"] for v in lat),
        gap_ms=median(v["gap_real_ms"]["p50"] for v in lat),
        dummy=sum(v["dummy"] for v in lat),
        rank_data=bool(ranks),
    )
    return overview, groups


def report(folder, out, complete=False):
    rows = []
    groups = []
    seen = set()
    for p in folder.glob("*.json"):
        row, detail = validate(read(p))
        key = (row["T"], row["case"], row["limit"])
        require(key not in seen, "duplicate E2E record")
        seen.add(key)
        rows.append(row)
        groups.extend(detail)
    require(rows and (not complete or len(rows) == 10), "E2E coverage")
    out.mkdir(exist_ok=True, parents=True)
    rows.sort(
        key=lambda x: (x["T"], ("native", "base", "four").index(x["case"]), x["limit"])
    )
    for r in rows:
        print(
            "E2E",
            r["T"],
            r["case"],
            r["limit"],
            round(r["per_card"], 2),
            *(round(r[k], 5) if r[k] else "-" for k in ("width", "distinct_dp")),
        )
    table(out / "throughput.csv", rows)
    if groups:
        table(
            out / "width.csv",
            sorted(groups, key=lambda x: (x["T"], x["case"], x["limit"], x["phase"])),
        )
