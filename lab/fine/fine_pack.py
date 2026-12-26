# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Validate every captured lane, preserve raw logs and encode representative calls."""

import argparse
import csv
import hashlib
import io
import json
import lzma
import zipfile
from pathlib import Path

import numpy as np


def require(ok, why):
    if not ok:
        raise ValueError(why)


def summarize(data, context):
    h, index, records = data
    name = context["call"]
    n = context["rows"]
    mode = context["mode"]
    stage = "ffn" if name.startswith("f") else name
    start = int(h[:, 0].min())
    stop = int(h[:, 1].max())
    counts = np.bincount((records[:, 0] & 255).astype(np.int32), minlength=67)
    result = dict(
        **context,
        begin=start,
        end=stop,
        span_us=(stop - start) / 1000,
        entries=len(records),
        max_lane=int(np.diff(index).max()),
        gemm=int(counts[1]),
        weights=int(counts[5]),
        epilogue=int(counts[6]),
        pull=int(counts[8]),
        push=int(counts[9]),
    )
    if stage == "send":
        return result
    routed = stage != "recv"
    shared = stage != "ffn"
    experts = 48 if mode == "ep8" else 96
    cp = int(mode[-1]) if stage == "ffn" else 4
    routes = n * 6 * cp // 4 if routed else 0
    blocks = experts * ((routes // experts + 255) // 256)
    shared_blocks = n // 256 if shared else 0
    # All routed blocks have 18 Linear1 and 20 Linear2 N blocks.
    tasks = (blocks + shared_blocks) * 38
    require(
        counts[1] == tasks and counts[5] == blocks * 38, (context, counts[:10], tasks)
    )
    require(
        counts[2] == blocks * 18 and counts[3] == (blocks + shared_blocks) * 20, context
    )
    require(counts[7] == (blocks + shared_blocks) * 20, context)
    if routed:
        require(np.all(h[32:64, 14] == blocks), context)
        if stage == "ffn":
            require(counts[64] == blocks*32, ("URMA doorbells",context,counts[64],blocks))
            require(counts[65] == ((blocks+15)//16)*32, ("URMA fences",context,counts[65],blocks))
            require(counts[66] == 1, ("owner drain",context,counts[66]))
            result.update(urma_commits=int(counts[64]), urma_fences=int(counts[65]))
        for code in (8, 9):
            sel = records[(records[:, 0] & 255) == code, 0]
            require(
                int((sel >> 56).sum()) == routes,
                (context, code, int((sel >> 56).sum())),
            )
    for i, key in enumerate(("dispatch", "linear1", "ring")):
        subset = records[(records[:, 0] & 255) == i + 2]
        durations = subset[:, 2] - subset[:, 1]
        require(int(durations.sum()) == int(h[:32, 10 + i].sum()), (context, key))
        result[key + "_us"] = float(durations.sum()) / 32000
        result[key + "_calls"] = len(subset)
        result[key + "_max_us"] = int(durations.max()) / 1000 if len(subset) else 0
    result["cleanup_us"] = float((h[:32, 8] - h[:32, 7]).mean()) / 1000
    result["routes"] = routes
    if stage == "ffn":
        result["claim_us"] = (int(h[:, 2].max()) - start) / 1000
        result["lane"] = int(h[0, 3])
    if context["level"] == 4:
        require(counts[18] > 0, (context, "no MAD"))
        if routed:
            require(counts[34] == counts[37] and counts[34] > 0, context)
            require(counts[51] == counts[57] == routes // 32, context)
    return result


def encode(dataset, prefix, arrays, level):
    h, ix, rows = arrays
    # At L4 only the first triplet has instruction markers. Keep the other
    # triplets on the server. At L3 retain all lanes.
    keep = [0, 32, 64] if level == 4 and len(h) == 96 else list(range(len(h)))
    counts = np.diff(ix)[keep]
    rows = np.concatenate([rows[ix[i] : ix[i + 1]] for i in keep])
    t0 = int(h[:, 0].min())
    key, t1, t2 = rows.T
    require(not len(rows) or int(t2.max()) - t0 < 2**31, "elapsed range")
    dataset[prefix + "h"] = h
    dataset[prefix + "ix"] = np.array([keep, counts], dtype="<u4")
    dataset[prefix + "key"] = (
        np.ascontiguousarray(key).view("u1").reshape(-1, 8).T.copy()
    )
    first = (t1 - t0).astype("<i4")
    dt = np.diff(first, prepend=np.int32(0))
    pair = np.stack([dt, (t2 - t1).astype("<i4")]).astype("<i4")
    dataset[prefix + "time"] = (
        pair.view("u1").reshape(2, -1, 4).transpose(0, 2, 1).copy()
    )


def decode(z, prefix):
    h = z[prefix + "h"]
    ix = z[prefix + "ix"]
    key = z[prefix + "key"].T.copy().view("<u8").reshape(-1)
    pair = z[prefix + "time"].transpose(0, 2, 1).copy().reshape(2, -1).view("<i4")
    t1 = (pair[0].cumsum() + int(h[:, 0].min())).astype("<u8")
    events = np.stack([key, t1, t1 + pair[1].astype("<u8")], axis=1)
    pos = 0
    by_lane = {}
    for core, count in ix.T.tolist():
        by_lane[core] = events[pos : pos + count]
        pos += count
    require(pos == len(events), "offsets")
    return h, by_lane


def package(run):
    summary = []
    datasets = {3: {}, 4: {}}
    paths = {}
    for f in sorted(run.glob("??[1248]-*.json")):
        record = json.loads(f.read_text())
        mode = record["mode"]
        rank = record["rank"]
        for n, item in record["series"].items():
            for capture in item["captures"]:
                path = run / capture["file"]
                level = capture["level"]
                paths[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
                with np.load(path, allow_pickle=False) as z:
                    calls = [k[:-2] for k in z.files if k.endswith("_h")]
                    for name in calls:
                        data = [z[name + "_" + suffix] for suffix in ("h", "i", "e")]
                        context = dict(
                            mode=mode, rank=rank, rows=int(n), level=level, call=name
                        )
                        summary.append(summarize(data, context))
                        if rank == 0 or (
                            rank == 4 and mode.startswith("cp") and name == "f0"
                        ):
                            prefix = f"{mode}_{n}_{name}_"
                            encode(datasets[level], prefix, data, level)
                            h, lanes = decode(datasets[level], prefix)
                            require(np.array_equal(h, data[0]), prefix)
                            for lane, events in lanes.items():
                                start, end = data[1][lane : lane + 2]
                                require(
                                    np.array_equal(events, data[2][start:end]), prefix
                                )
    require(summary, "no captures")
    with open(run / "calls.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for x in summary for k in x))
        )
        w.writeheader()
        w.writerows(summary)
    (run / "raw_sha256.json").write_text(json.dumps(paths, indent=2))
    with zipfile.ZipFile(run / "metrics.zip", "w", zipfile.ZIP_DEFLATED) as pack:
        for f in [
            *run.glob("??[1248]-*.json"),
            run / "calls.csv",
            run / "raw_sha256.json",
            *run.glob("manifests/*.json"),
        ]:
            pack.write(f, f.relative_to(run))
    for lvl, d in datasets.items():
        b = io.BytesIO()
        np.savez(b, **d)
        path = run / f"level{lvl}.npz.xz"
        path.write_bytes(lzma.compress(b.getvalue(), preset=3))
        print(
            "PACKED",
            path.name,
            path.stat().st_size,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    print(
        "FULL_RECORDS_OK", len(paths), len(summary), sum(x["entries"] for x in summary)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    package(p.parse_args().run)
