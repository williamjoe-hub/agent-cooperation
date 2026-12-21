"""Repack V6 and verify its frozen weights. Full mode rebuilds from public logs.

Run python -E -B src/rebuild6.py [--quick] from the extracted project.
All generated files go to build/. Both modes check the complete ZIP byte digest.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np

from freeze import freeze, manifest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
LOG = ROOT / "logs"
BUILD = ROOT / "build"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identical(candidate, frozen):
    with (
        np.load(candidate, allow_pickle=False) as a,
        np.load(frozen, allow_pickle=False) as b,
    ):
        require(
            sorted(a.files) == sorted(b.files), f"Array names differ in {candidate}"
        )
        for key in a.files:
            x, y = a[key], b[key]
            require(
                x.dtype == y.dtype and np.array_equal(x, y),
                f"Mismatch in {candidate} [{key}]",
            )
    print("Arrays match", frozen.name, flush=True)


def check_sources():
    lines = (LOG / "manifest.txt").read_text(encoding="utf-8-sig").splitlines()
    expected = dict(line.split() for line in lines)
    require(len(lines) == len(expected), "Duplicate entry in logs/manifest.txt")
    archive_hash = expected.pop("oj.zip")
    require(
        sorted(expected) == manifest(),
        "Submission file list differs from logs/manifest.txt",
    )
    for name, digest in expected.items():
        require(sha(SRC / name) == digest, f"Frozen file mismatch in {name}")
    if (ROOT / "oj.zip").exists():
        require(
            sha(ROOT / "oj.zip") == archive_hash,
            "Existing oj.zip differs from the manifest",
        )
    for name in ("model.npz", "response.npz", "skills.npz"):
        identical(ROOT / "v5/src" / name, SRC / name)
    return expected, archive_hash


def check_trials():
    """Recompute the gate inputs from matched individual returns."""
    gated = json.loads((LOG / "training-gate6.json").read_bytes())
    extended = json.loads((LOG / "extend6.json").read_bytes())
    n = gated["config"]["n"]
    start = gated["config"]["offset"]
    expected = {
        (i, s) for i in range(10) for s in ("balanced", "delivery", "patient", "rush")
    }
    for a, b in zip(gated["results"], extended["results"], strict=True):
        key = a["index"], a["style"]
        require(
            key in expected and key == (b["index"], b["style"]), f"Unpaired trial {key}"
        )
        expected.remove(key)
        require(
            n == a["n"] == len(b["rows"]) and len(a["rows"]) == 2 * n, f"Episode count mismatch in {key}"
        )
        ref, changed = a["rows"][:n], a["rows"][n:]
        for i, (old, new, other) in enumerate(
            zip(ref, changed, b["rows"], strict=True)
        ):
            require(
                (old["mode"], new["mode"]) == (0, 1), f"Wrong treatment order in {key}"
            )
            require(old["orders"] == other["old"], f"V5 scores differ in {key}")
            for row in (old, new, other):
                require(
                    row["seed"] == start + key[0] * 1000 + i and row["role"] == i % 2,
                    f"Seed or role mismatch in {key} episode {i}",
                )
        for record, compared in ((a, changed), (b, b["rows"])):
            gain = sum(
                y["orders"] - x["orders"] for x, y in zip(ref, compared, strict=True)
            )
            require(record["delta"] == gain / n, f"Incorrect recorded gain in {key}")
    require(not expected, f"Missing selection trials {expected}")


def run(script, *args):
    subprocess.run(
        [sys.executable, "-E", "-B", f"src/{script}.py", *args], cwd=ROOT, check=True
    )


def rebuild():
    check_trials()
    for prefix, count in (("roll", 20), ("extraq", 12), ("style6", 20)):
        require(
            len(list(LOG.glob(f"{prefix}-*.json.gz"))) == count,
            f"Check logs/{prefix}-*.json.gz",
        )
    # All three trainers reuse the same scratch files, so keep these invocations sequential.
    common = (
        "--logs",
        "roll",
        "extraq",
        "style6",
        "--audit",
        "--discount",
        "0.994",
        "--workers",
        "3",
    )
    run("context6", *common, "--name", "deliver6", "--partner", "1")
    run("context6", *common, "--name", "patient6", "--partner", "2")
    run("make_values", *common, "--name", "full6")
    run("checkq6")
    run("train_gate6", "--rebuild")
    run("extend6", "--rebuild")
    for name in ("values", "gate", "special6"):
        output = name if name == "special6" else name + "6"
        identical(BUILD / f"{output}.npz", SRC / f"{name}.npz")


def main(quick):
    BUILD.mkdir(exist_ok=True)
    expected, archive_hash = check_sources()
    if not quick:
        rebuild()
    archive = BUILD / "repacked.zip"
    freeze(archive)
    with ZipFile(archive) as z:
        require(sorted(z.namelist()) == sorted(expected), "Unexpected ZIP contents")
        for name, digest in expected.items():
            require(
                hashlib.sha256(z.read(name)).hexdigest() == digest,
                f"ZIP mismatch in {name}",
            )
    require(
        sha(archive) == archive_hash,
        "ZIP bytes differ despite identical individual files",
    )
    print("Archive byte match True")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip value training and gate reconstruction.",
    )
    main(parser.parse_args().quick)

