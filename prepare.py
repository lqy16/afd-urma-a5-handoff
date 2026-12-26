"""Pin two AFD trees on an online Linux machine. Verify and pack for an offline host."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
DG = Path("csrc/npu/deep_gemm")
SRC = ROOT / "sources"
LOCK = json.loads((ROOT / "sources.lock.json").read_text())
REPO = "https://github.com/lqy16/afd-plugin.git"
PATHS = ["LICENSE", "afd_va035_offline.sh", "afd_plugin", "recipe/npu/va035", str(DG)]
SKIP = Path("afd_plugin/connectors/npu/bin")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def manifest(root):
    items = []
    for f in sorted(root.rglob("*")):
        if f.is_symlink():
            raise ValueError(f"Unexpected symlink {f}")
        if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
            items.append(f"{f.relative_to(root).as_posix()} {sha(f.read_bytes())}\n")
    return {"files": len(items), "sha256": sha("".join(items).encode())}


def verify(root, kind):
    values = manifest(root)
    if not all(values[k] == LOCK[kind][k] for k in values):
        raise ValueError(
            f"{root} mismatched or missing. Expected {LOCK[kind]}, got {values}. Use an empty sources directory."
        )
    print("VERIFIED", kind, LOCK[kind]["commit"], values["files"], flush=True)


def export(repo, rev, out):
    git = ["git", "-C", str(repo)]
    key = subprocess.check_output(
        [*git, "rev-parse", rev + "^{tree}"], text=True
    ).strip()
    blob = subprocess.check_output([*git, "archive", rev, "--", *PATHS])
    out.mkdir()
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        for item in tar:
            p = Path(item.name)
            if (
                p.is_absolute()
                or ".." in p.parts
                or not (item.isfile() or item.isdir())
            ):
                raise ValueError(item.name)
            if (
                item.isdir()
                or p.is_relative_to(SKIP)
                or p.suffix == ".md"
                or p.name in ("sweep_cann.sh", "sweep_cann.py", "report_cann.py")
            ):
                continue
            tgt = out / p
            tgt.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(item) as a, tgt.open("xb") as b:
                shutil.copyfileobj(a, b)
            tgt.chmod(item.mode & 0o755)
    return key


def fetch():
    SRC.mkdir(exist_ok=True)
    todo = [k for k in LOCK if not (SRC / k).exists()]
    if not todo:
        return
    with tempfile.TemporaryDirectory(dir=SRC) as d:
        git = ["git", "-C", d]
        subprocess.run([*git, "init", "--bare", "-q"], check=True)
        refs = [LOCK[k]["commit"] for k in todo]
        subprocess.run(
            [*git, "fetch", "--depth=1", "--no-tags", REPO, *refs],
            check=True,
            env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0"),
        )
        for k in todo:
            dest = Path(d) / "snapshot"
            tree = export(d, LOCK[k]["commit"], dest)
            if tree != LOCK[k]["tree"]:
                raise ValueError(f"{k} tree mismatch")
            verify(dest, k)
            dest.rename(SRC / k)


def pack():
    p = ROOT / "dist/afd-urma-a5-handoff.tar.gz"
    p.parent.mkdir(exist_ok=True)
    with tarfile.open(p, "w:gz") as out:
        for name in [
            "LICENSE",
            "README.md",
            "sources.lock.json",
            "prepare.py",
            "run.py",
            "a5.sh",
            "docs",
            "tools",
            "lab",
            "reference",
            *[f"sources/{k}" for k in LOCK],
        ]:
            path = ROOT / name
            if not path.exists():
                raise FileNotFoundError(path)
            for f in sorted(path.rglob("*")) if path.is_dir() else [path]:
                if f.is_symlink():
                    raise ValueError(f)
                if not f.is_file() or "__pycache__" in f.parts or f.suffix == ".pyc":
                    continue
                with f.open("rb") as src:
                    info = out.gettarinfo(
                        str(f),
                        arcname="afd-urma-a5-handoff/" + f.relative_to(ROOT).as_posix(),
                    )
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    out.addfile(info, src)
    p.with_suffix(".gz.sha256").write_text(f"{sha(p.read_bytes())}  {p.name}\n")
    print("PACKED", p)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["fetch", "verify", "pack"])
    mode = cli.parse_args().action
    if mode != "verify":
        fetch()
    for key in LOCK:
        verify(SRC / key, key)
    if mode == "pack":
        pack()
