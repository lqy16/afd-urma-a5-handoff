"""Recompute measurements from a clean checkout without a device or model."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

import e2e
import fan3
import one
import report_nova_return

ROOT = Path(__file__).resolve().parents[1]


def links(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for n in (1, 2):
        run = dst / f"fan3-{n}"
        run.mkdir(exist_ok=True)
        archive = run / f"raw{n}.zip"
        shutil.copy2(src / archive.name, archive)
        fan3.main(archive)
        shutil.copy2(run / "detail.csv", dst / f"fan3_layer{n - 1}.csv")
    shutil.copy2(src / "one.zip", dst / "one.zip")
    one.report(dst)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "suite", nargs="?", choices=["all", "op", "e2e", "links", "fine"], default="all"
    )
    p.add_argument("--out", type=Path, default=ROOT / "reports")
    p.add_argument("--data", type=Path, default=ROOT / "reference")
    p.add_argument("--xlsx", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    ref = args.data.resolve() == (ROOT / "reference").resolve()
    if ref:
        for line in (args.data / "SHA256SUMS").read_text().splitlines():
            h, k = line.split("  ", 1)
            if hashlib.sha256((args.data / k).read_bytes()).hexdigest() != h:
                raise ValueError(k)
    suites = ["op", "e2e", "links", "fine"] if args.suite == "all" else [args.suite]
    for k in suites:
        src = args.data / k
        dst = args.out / k
        if src.resolve() == dst.resolve():
            raise ValueError("Separate input from output")
        if k == "op":
            report_nova_return.report(src / "raw.zip", dst)
        if k == "e2e":
            e2e.report(src, dst, ref)
        if k == "fine":
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "lab/fine/fine_report.py"),
                    str(src / "metrics.zip"),
                    "--out",
                    str(dst),
                ],
                check=True,
            )
        if k == "links":
            links(src, dst)
            if args.xlsx:
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(ROOT / "tools/bandwidth_book.py"),
                        str(dst),
                    ],
                    check=True,
                )
        print("REPLAY_OK", k, dst)


if __name__ == "__main__":
    main()
