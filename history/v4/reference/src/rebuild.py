"""Recreate the frozen submission from per-episode data, without re-training."""

from pathlib import Path
import hashlib
import subprocess
import sys
import json
import numpy as np
from freeze import manifest, freeze

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "logs"
EXPERIENCE = [
    "search",
    "experience",
    "door",
    "relay",
    "relay_extra",
    "relay_final",
    "handoff",
]


def check_model(artifact, original):
    with np.load(artifact, allow_pickle=False) as f:
        assert sorted(f.files) == sorted(original)
        for k in f.files:
            assert np.array_equal(f[k], original[k]), (artifact, k)


def main():
    record = json.loads((DATA / "verify.json").read_bytes())
    expected = record["files_sha256"]
    assert sorted(expected) == manifest()
    for n, h in expected.items():
        if n.endswith(".py"):
            assert hashlib.sha256((ROOT / "src" / n).read_bytes()).hexdigest() == h, n
    models = {}
    for name in ("model", "skills", "response"):
        with np.load(ROOT / "src" / f"{name}.npz", allow_pickle=False) as f:
            models[name] = dict(f)

    def run(where, *cmd):
        subprocess.run([sys.executable, "-B", "-E", *cmd], cwd=where, check=True)

    run(ROOT / "base", "src/train.py", "--export-only")
    src = ROOT / "base" / "logs" / "AB.npz"
    check_model(src, models["model"])
    (ROOT / "src" / "model.npz").write_bytes(src.read_bytes())
    run(ROOT, "src/graph.py", "--workers", "4", "--logs", *EXPERIENCE)
    run(ROOT, "src/learn.py", "--export-only")
    for name, model in models.items():
        check_model(ROOT / "src" / f"{name}.npz", model)
    freeze()
    same = (
        hashlib.sha256((ROOT / "oj.zip").read_bytes()).hexdigest()
        == record["archive_sha256"]
    )
    print("Identical parameters. Byte-identical ZIP:", same)
    run(ROOT, "src/results.py", "--suite", "final", "fresh", "extra")


if __name__ == "__main__":
    main()
