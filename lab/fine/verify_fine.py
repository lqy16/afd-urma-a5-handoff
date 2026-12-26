# SPDX-License-Identifier: Apache-2.0
"""Read back every generated trace through Perfetto Trace Processor."""

import argparse
import csv
import hashlib
import io
import shutil
import subprocess
from pathlib import Path

QUERY = """
SELECT count(*),count(distinct track_id),min(ts),max(ts+dur),min(dur),sum(dur<0),
 (SELECT count(*) FROM stats WHERE severity='error' AND value>0),
 sum(category='wait' AND track_id in
     (select id from track where name='Cube waits only')),
 sum(case when name='Wait dispatch' AND track_id in
     (select id from track where name='Cube waits only') then dur else 0 end),
 sum(category='task' AND track_id in (select id from track where name='Cube tasks')),
 sum(name='URMA submit block' AND category='URMA'),
 sum(name='Checkpoint posted to CQ observed'),sum(name='Wait all AIV1 completions'),
 (SELECT count(*) FROM track WHERE name='Cube tasks')
 FROM slice
"""


def check_dir(folder, tp):
    rows = []
    expected = {
        f"{mode}_T{n}_{frame}.pftrace"
        for mode in ["cp1", "cp2", "cp4"]
        for n in [4096, 32768]
        for frame in ["send", "recv", "f0"]
    }
    assert {p.name for p in folder.glob("*.pftrace")} == expected, folder
    for f in sorted(folder.glob("*.pftrace")):
        proc = subprocess.run(
            [str(tp), "--no-agent", "query", str(f), QUERY],
            capture_output=True,
            text=True,
            check=True,
        )
        values = list(csv.reader(io.StringIO(proc.stdout)))[1:]
        assert len(values) == 1
        (
            n,
            tracks,
            start,
            end,
            short,
            invalid,
            errors,
            waits,
            dispatch,
            gemm,
            sub,
            cq,
            drain,
            cores,
        ) = map(int, values[0])
        assert start == invalid == errors == 0 and n > 0 and end > 0 and short >= 0, (
            f,
            values,
        )
        if "send" not in f.name:
            assert (
                waits > 0 and gemm > 0 and cores == (32 if folder.name == "L3" else 1)
            )
        if "_f0" in f.name:
            assert sub > 0 and cq > 0 and drain == 1, (f, values)
        rows.append([f.name, *values[0], hashlib.sha256(f.read_bytes()).hexdigest()])
    with (folder.parent / (folder.name + "_checks.csv")).open("w", newline="") as fw:
        w = csv.writer(fw)
        w.writerow(
            [
                "file",
                "slices",
                "tracks",
                "start_ns",
                "end_ns",
                "min_duration_ns",
                "bad_duration",
                "errors",
                "named_waits",
                "dispatch_ns_sum",
                "gemm_tasks",
                "submits",
                "cq_observations",
                "owner_drain",
                "cube_tracks",
                "sha256",
            ]
        )
        w.writerows(rows)
    print(folder, len(rows), "verified")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--tp", type=Path, default=shutil.which("trace_processor_shell"))
    opts = p.parse_args()
    tp = opts.tp or next(
        (Path.home() / ".local/share/perfetto/prebuilts").glob(
            "trace_processor_shell-*"
        )
    )
    for folder in opts.paths:
        check_dir(folder, tp)
