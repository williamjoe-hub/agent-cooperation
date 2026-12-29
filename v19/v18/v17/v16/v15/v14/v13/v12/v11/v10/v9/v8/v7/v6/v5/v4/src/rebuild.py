"""Validate a delivery and independently rebuild the updated models under build/.

Usage: python -B src/rebuild.py [--quick]
The reference version has its own independent src/rebuild.py in reference/.
"""

from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
import numpy as np
from freeze import manifest, freeze
from gate import fit

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
LOG = ROOT / "logs"
REF = ROOT / "reference"
OUT = ROOT / "build"


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def same(a, b):
    with (
        np.load(a, allow_pickle=False) as first,
        np.load(b, allow_pickle=False) as second,
    ):
        assert set(first.files) == set(second.files), (a, b)
        for name in first.files:
            x, y = first[name], second[name]
            assert x.dtype == y.dtype and np.array_equal(x, y), (name, a, b)
    print(a.name, "all arrays equal", flush=True)


def run(*cmd):
    subprocess.run([sys.executable, "-B", "-E", *cmd], check=True, cwd=ROOT)


def main(quick):
    OUT.mkdir(exist_ok=True)
    record = dict(
        line.split()
        for line in (LOG / "manifest.txt").read_text(encoding="utf-8-sig").splitlines()
    )
    expect = record.pop("oj.zip")
    assert sorted(record) == manifest()
    for name, expected in record.items():
        assert digest(SRC / name) == expected, name
    for name in ("model.npz", "response.npz"):
        same(REF / "src" / name, SRC / name)
    fit(LOG / "select.json", OUT / "gate.npz")
    same(OUT / "gate.npz", SRC / "gate.npz")
    if not quick:
        run(
            "src/retime.py",
            "--input",
            "reference/src/skills.npz",
            "--logs",
            "reference/logs",
            "--output",
            "build/skills.npz",
            "--audit",
        )
        same(OUT / "skills.npz", SRC / "skills.npz")
        run("src/make_values.py", "--workers", "4", "--name", "cache_values", "--audit")
        same(OUT / "cache_values.npz", SRC / "values.npz")
    archive = OUT / "repacked.zip"
    freeze(archive)
    with zipfile.ZipFile(archive) as z:
        for name, expected in record.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == expected
    print("ZIP byte match:", digest(archive) == expect, "/ all file hashes verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    main(parser.parse_args().quick)
