"""Build and run the two pinned VA035 variants inside the reference A5 image."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from prepare import ROOT, SRC, LOCK, DG, verify, sha
from tools import e2e

IDLE_SECONDS = 300
MODEL_HASHES = {
    "config.json": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
    "model.safetensors.index.json": "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8",
    "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    "tokenizer_config.json": "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547",
}


def check(condition, error):
    if not condition:
        raise RuntimeError(error)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def idle():
    proc = subprocess.run(
        ["npu-smi", "info"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )
    check(proc.returncode == 0, proc.stdout[-1200:])
    return proc.stdout.count("No running processes found in NPU") == 8


def wait_for_idle():
    start = None
    last = None
    print("Waiting for all 8 NPUs to be idle for 300s", flush=True)
    while True:
        empty = idle()
        now = time.monotonic()
        if last is not None and now - last > 20:
            start = None
        last = now
        if not empty:
            if start is not None:
                print("Busy, resetting idle interval", flush=True)
            start = None
        elif start is None:
            start = now
            print("8 idle devices observed", flush=True)
        elif now - start >= IDLE_SECONDS and idle():
            return
        time.sleep(5)


def check_model(model):
    for name, digest in MODEL_HASHES.items():
        check(
            sha((model / name).read_bytes()) == digest,
            f"Unexpected model file {model / name}",
        )
    shards = set(read(model / "model.safetensors.index.json")["weight_map"].values())
    check(
        len(shards) == 48 and all((model / name).stat().st_size > 8 for name in shards),
        "Need all 48 Flash 1017 shards",
    )
    print("MODEL_OK", model, flush=True)


VARIANTS = ("base4", "base32", "four")
BUILD_SETS = {
    "core": VARIANTS,
    "op": ("base32", "four"),
    "e2e": VARIANTS,
    "all": (*VARIANTS, "fine", "sweep", "links"),
}
EXTRAS = ("sweep", "fine", "links")
MODEL_MODES = ("e2e", "accuracy", "smoke", "full", "calibrate", "profile", "counters")
CONTEXT = Path("afd_plugin/v1/worker/npu/flash_metrics.py")


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    b = sub.add_parser("build")
    b.add_argument("suite", choices=(*VARIANTS, *BUILD_SETS, *EXTRAS))
    for action in ("run", "plan"):
        r = sub.add_parser(action)
        r.add_argument("suite", choices=("op", "core", *MODEL_MODES, *EXTRAS))
        r.add_argument("--case", choices=["native", "base", "four", "both", "all"])
        r.add_argument("--size", choices=["4k", "32k", "both"])
        r.add_argument("--limit", type=int, choices=(1, 8))
    return cli.parse_args()


def stages(opt):
    """Labels bind completed markers to build, context, transport and merge limit."""
    suite = opt.suite
    if suite not in MODEL_MODES:
        check(
            not (opt.case or opt.size or opt.limit),
            "Select case/size/limit only with framework suites",
        )
    if suite in ("op", "core"):
        yield ("op", "four", 0, 1)
    if suite in EXTRAS:
        yield (suite, suite, 0, 1)
    if suite not in MODEL_MODES and suite != "core":
        return
    if suite == "core":
        suite = "e2e"
    fixed = suite in ("accuracy", "smoke", "full")
    check(not fixed or opt.size in ("4k", None), f"{suite} uses 4K")
    if suite == "calibrate":
        check(opt.limit in (8, None), "Calibration uses limit 8")
    case = opt.case or ("all" if suite in ("accuracy", "e2e") else "both")
    if case in ("all", "native"):
        check(suite in ("accuracy", "e2e"), "Native is available with accuracy and e2e")
    if case == "native":
        check(not opt.limit, "Native does not merge")
    variants = (
        ["base", "four"]
        if case in ("both", "all")
        else ([] if case == "native" else [case])
    )
    size = opt.size or ("both" if suite == "e2e" else "4k")
    sizes = {"4k": [4096], "32k": [32768], "both": [4096, 32768]}[size]
    for n in sizes:
        ref = "base4" if n == 4096 else "base32"
        if case in ("native", "all") or suite == "accuracy":
            yield (
                "native-accuracy" if suite == "accuracy" else "native-benchmark",
                ref,
                n,
                0,
            )
        for variant in variants:
            path = ref if variant == "base" else "four"
            if suite in ("e2e", "calibrate", "profile", "counters"):
                yield ("calibrate", path, n, 8)
                if suite == "calibrate":
                    continue
                limits = (
                    [opt.limit]
                    if opt.limit
                    else ([8] if suite == "profile" else [1, 8])
                )
                for lim in limits:
                    yield (
                        "profile" if suite == "profile" else "benchmark",
                        path,
                        n,
                        lim,
                    )
            else:
                for lim in (
                    [opt.limit] if opt.limit else ([1, 8] if suite == "smoke" else [8])
                ):
                    yield (suite, path, n, lim)


def config(name, n=4096, limit=8, counters=False):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("AFD_", "DG_", "NOVA_", "FINE_", "BS_"))
    }
    env.update(
        MODEL_PATH=os.environ.get(
            "MODEL_PATH", "/mnt/xds/sfs/DeepSeek-V4.1-Flash-1017/v1"
        ),
        MAX_JOBS="6",
        PYTHONDONTWRITEBYTECODE="1",
        AFD_STEPS="120",
        AFD_INITIAL_GIB="8" if n == 32768 else "4",
        AFD_MARGIN_GIB="4",
        AFD_MBT=str(2 * n),
        NATIVE_MBT=str(n),
        AFD_MAX_MBT="8192" if name == "base4" else "65536",
        INPUT_LEN=str(n),
        DP_INPUT_LENS="",
        DP_BATCH_SIZES="",
        AFD_DG_SOURCE_ORDER="interleaved",
        AFD_DG_MERGE_LIMIT=str(limit or 1),
        AFD_DG_COMBINE_TRANSPORT="urma",
        AFD_DG_FFN_PROFILE=str(int(counters)),
    )
    return env


def execute(dir_, label, cmd, env, device=False):
    if device:
        check(idle(), "Device occupied between phases. Retry after it clears.")
    log = dir_ / (label + "-" + str(time.time_ns()) + ".log")
    print("START", label, "log", log, flush=True)
    with log.open("w") as stream:
        proc = subprocess.run(
            cmd, cwd=dir_, env=env, stdout=stream, stderr=subprocess.STDOUT
        )
    text = log.read_text(errors="replace")
    if proc.returncode:
        print(text[-4500:], file=sys.stderr)
        raise RuntimeError(f"{label} exited {proc.returncode}. See {log}")
    print("PASS", label, flush=True)
    return text


def field(text, key):
    values = [line[len(key) :] for line in text.splitlines() if line.startswith(key)]
    check(len(values) == 1 and values[0], f"Expected one {key} record")
    return values[0]


def expected(source, p, name):
    data = p.read_bytes()
    if name == "base32" and p.relative_to(source) == CONTEXT:
        check(data.count(b"MAX_MODEL_LEN = 16384\n") == 1, "unexpected 32K source")
        data = data.replace(b"MAX_MODEL_LEN = 16384\n", b"MAX_MODEL_LEN = 32896\n")
    return data


def compare_inputs(src, dst, name):
    for f in src.rglob("*"):
        if f.is_file() and "__pycache__" not in f.parts:
            other = dst / f.relative_to(src)
            check(
                other.is_file() and expected(src, f, name) == other.read_bytes(),
                f"Build inputs changed at {other}, use another TRIAL",
            )


def materialize(work, name):
    path = work / name
    kind = "four" if name in ("four", "links") else "base"
    src = SRC / kind
    dst = path / "src1" if name == "links" else path
    if not dst.exists():
        shutil.copytree(src, dst)
        if name == "base32":
            (dst / CONTEXT).write_bytes(expected(src, src / CONTEXT, name))
    compare_inputs(src, dst, name)
    if name in ("fine", "links"):
        overlay = ROOT / "lab" / name
        dest = path / DG if name == "fine" else path
        for f in overlay.iterdir():
            if f.is_file() and not (dest / f.name).exists():
                shutil.copy2(f, dest / f.name)
        compare_inputs(overlay, dest, name)
    return path


def active(path):
    return (
        path
        / DG
        / "build"
        / ("va035-four-current" if path.name == "four" else "va035-current")
    ).resolve(strict=True)


def require_build(work, name):
    path = work / name
    marker = path / "built.json"
    check(marker.is_file(), f"Build {name} first in {work}")
    info = read(marker)
    check(
        info["path"] == str(path) and info["lock"] == LOCK,
        "Moved or stale build. Change TRIAL.",
    )
    materialize(work, name)
    if name in VARIANTS:
        target = active(path)
        check(
            str(target) == info["target"]
            and "ASYNC_BUILD_OK" in (target / "offline.log").read_text(),
            "Extension changed",
        )
        if name == "four":
            check(
                (target / "build/return-ccu/libdg_shard_return.so").is_file(),
                "missing ShardReturn",
            )
    return info


def build(work, name):
    path = materialize(work, name)
    marker = path / "built.json"
    if marker.exists():
        require_build(work, name)
        print("READY", name)
        return
    info = dict(path=str(path), lock=LOCK)
    env = config(name, 4096 if name == "base4" else 32768)
    if name in VARIANTS:
        env["AFD_RUN_ROOT"] = str(path / "build-logs")
        text = execute(
            path, "build", ["bash", "afd_va035_offline.sh", "build", "inside"], env
        )
        check(
            "BUILD_OK DG max_mbt=" + env["AFD_MAX_MBT"] + " " in text,
            "missing build confirmation",
        )
        info["target"] = str(active(path))
    elif name == "links":
        for script in ["fan_b2.sh", "single_b1.sh", "layer1_build.sh"]:
            execute(path, script, ["bash", script], env)
    else:
        text = execute(
            path / DG,
            "build",
            ["bash", "build_fine.sh" if name == "fine" else "build_sweep.sh"],
            env,
        )
        info["target"] = field(
            text, "FINE_BUILD_OK " if name == "fine" else "BS_BUILD="
        )
        check(Path(info["target"]).is_dir(), "missing sweep build")
    save(marker, info)
    require_build(work, name)


def run_op(work):
    # The portable package has no .git. The immutable manifest replaces the original two Git guards.
    require_build(work, "base32")
    path = work / "four" / DG
    body = (path / "measure_nova_return.sh").read_text().splitlines()
    guards = [line for line in body if 'git -C "$reference"' in line]
    check(
        len(guards) == 2 and LOCK["base"]["commit"] in guards[0],
        "unexpected reference guard",
    )
    runner = path / "paired.sh"
    runner.write_text("\n".join(x for x in body if x not in guards) + "\n")
    out = work / "results/op"
    out.mkdir(parents=True, exist_ok=True)
    text = execute(
        path,
        "paired",
        ["bash", runner.name, str(work / "base32")],
        config("four", 32768, 1),
        True,
    )
    run = Path(field(text, "RETURN_CMP_OK "))
    shutil.copy2(run / "raw.zip", out / "raw.zip")
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "tools/report_nova_return.py"),
            str(out / "raw.zip"),
            "--out",
            str(out),
        ],
        check=True,
    )
    print("REPORT", out)


def run_lab(work, name, info):
    path = work / name
    env = config(name, 32768, 1)
    out = work / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    if name == "links":
        for script, archive in [
            ("fan_r1.sh", "raw1.zip"),
            ("fan_r2.sh", "raw2.zip"),
            ("single_r1.sh", "one.zip"),
        ]:
            text = execute(path, script, ["bash", script], env, True)
            result = Path(field(text, "MEASUREMENT="))
            shutil.copy2(result, out / archive)
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "tools/replay.py"),
                "links",
                "--data",
                str(work / "results"),
                "--out",
                str(work / "reports"),
            ],
            check=True,
        )
        return
    dg = path / DG
    if name == "fine":
        env["FINE_BUILD"] = info["target"]
        text = execute(
            dg,
            "fine",
            [
                "bash",
                "run_fine.sh",
                "--rows",
                "4096",
                "32768",
                "--rounds",
                "3",
                "--repeat",
                "6",
            ],
            env,
            True,
        )
        run = Path(field(text, "FINE_DONE "))
        subprocess.run(
            [sys.executable, "-B", "fine_pack.py", str(run)],
            env=env,
            cwd=dg,
            check=True,
        )
        for f in ("metrics.zip", "level3.npz.xz", "level4.npz.xz"):
            shutil.copy2(run / f, out / f)
        subprocess.run(
            [
                sys.executable,
                "-B",
                "fine_report.py",
                str(out / "metrics.zip"),
                "--out",
                str(out / "analysis"),
            ],
            cwd=dg,
            env=env,
            check=True,
        )
    else:
        env.update(BS_BUILD=info["target"], BS_MODES="ep4 ep8 cp4 cp2 cp1")
        text = execute(dg, "sweep", ["bash", "sweep_bs.sh"], env, True)
        run = Path(field(text, "SWEEP_DONE "))
        shutil.copy2(run / "raw.zip", out / "raw.zip")
        subprocess.run(
            [
                sys.executable,
                "-B",
                "sweep_report.py",
                str(out / "raw.zip"),
                "--out",
                str(out),
            ],
            cwd=dg,
            env=env,
            check=True,
        )
    print("REPORT", out)


def phase(work, entry, counters):
    mode, name, n, lim = entry
    case = (
        "native"
        if mode.startswith("native-")
        else ("four" if name == "four" else "base")
    )
    family = "counters" if counters else "normal"
    runs = work / "runs" / family / str(n) / case
    runs.mkdir(parents=True, exist_ok=True)
    env = config(name, n, lim, counters)
    env["AFD_RUN_ROOT"] = str(runs)
    if case == "native":
        env["AFD_INITIAL_GIB"] = "4"
    # Accuracy compares both public answers and native token IDs.
    if mode == "accuracy":
        ref = runs.parent / "native/native-accuracy.json"
        check(ref.is_file(), "Run native-accuracy first")
        shutil.copy2(ref, runs / ref.name)
    if mode == "benchmark":
        ref = runs.parent / "native/native-benchmark.json"
        if ref.is_file():
            shutil.copy2(ref, runs / ref.name)
    label = f"{family}-{mode}-{case}-{n}-{lim}"
    stamp = work / "completed" / (label + ".json")
    if stamp.is_file():
        receipt = read(stamp)
        check(
            receipt["model"] == str(Path(env["MODEL_PATH"]).resolve()),
            "Model changed, start a fresh TRIAL",
        )
        run = Path(receipt["path"])
        check(
            sha((run / "summary.json").read_bytes()) == receipt["hash"],
            "Modified summary",
        )
        print("REUSE", label, run)
    else:
        text = execute(
            work / name,
            label,
            ["bash", "afd_va035_offline.sh", mode, "inside"],
            env,
            True,
        )
        run = Path(field(text, "RUN_DIR="))
    s = read(run / "summary.json")
    check(s["mode"] == mode, "unexpected mode")
    if case != "native":
        check(
            (s["merge_limit"], s["combine_transport"], s["source_order"])
            == (lim, "urma", "interleaved"),
            "runtime mismatch",
        )
        check(s["dg_build"]["ffn_profile"] == counters, "profile mismatch")
    if mode == "accuracy":
        check(s.get("native_match"), "Native comparison missing or different")
    if mode in ("calibrate", "full"):
        check(
            read(runs / "calibration.json")["signature"] == s["signature"],
            "Calibration changed. Use a new TRIAL.",
        )
    if mode == "profile":
        check((run / "profile_index.csv").is_file(), "Missing profiler exports")
    if counters:
        check((run / "ffn_pipeline.csv").is_file(), "Missing counters")
    if mode.endswith("benchmark") and not counters:
        obj = e2e.capture(run, case, n, lim)
        result, _ = e2e.validate(obj)
        e2e.save(work / "results/e2e" / f"{n}-{case}-{lim}.json", obj)
        print("MEASURED", result)
    save(
        stamp,
        dict(
            path=str(run),
            model=str(Path(env["MODEL_PATH"]).resolve()),
            hash=sha((run / "summary.json").read_bytes()),
        ),
    )
    print("RUN", run, flush=True)


def execute_plan(work, opts, plan):
    names = {x[1] for x in plan}
    if opts.suite in ("op", "core"):
        names.add("base32")
    builds = {name: require_build(work, name) for name in sorted(names)}
    if any(n for _, _, n, _ in plan):
        check_model(Path(config("four")["MODEL_PATH"]))
    wait_for_idle()
    for entry in plan:
        mode, name, n, limit = entry
        if mode == "op":
            run_op(work)
        elif mode in EXTRAS:
            run_lab(work, name, builds[name])
        else:
            phase(work, entry, opts.suite == "counters")
    if any(e[0].endswith("benchmark") for e in plan) and opts.suite != "counters":
        e2e.report(work / "results/e2e", work / "reports/e2e")


def main():
    args = options()
    if args.action != "build":
        tasks = list(stages(args))
        for row in tasks:
            print("PLAN", *row, flush=True)
        if args.action == "plan":
            return
    check(sys.flags.optimize == 0, "Run with assertions enabled")
    check(not re.search(r"[\s:]", str(ROOT)), "Use a path without spaces or colons")
    trial = os.environ.get("TRIAL", "trial01")
    check(re.fullmatch(r"[A-Za-z0-9_-]+", trial), "Invalid TRIAL")
    work = ROOT / "work" / trial
    work.mkdir(parents=True, exist_ok=True)
    for k in LOCK:
        verify(SRC / k, k)
    with (work / ".active").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "build":
            for name in BUILD_SETS.get(args.suite, (args.suite,)):
                build(work, name)
        else:
            execute_plan(work, args, tasks)
    print("OUTPUT", work)


if __name__ == "__main__":
    main()
