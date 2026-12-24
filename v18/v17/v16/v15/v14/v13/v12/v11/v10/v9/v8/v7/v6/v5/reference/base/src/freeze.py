"""Freeze one ensemble into a byte-reproducible OJ archive."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def freeze(variant):
    weight = ROOT / "logs" / f"{variant}.npz"
    code = ROOT / "src" / "submission.py"
    with np.load(weight, allow_pickle=False) as model:
        assert model["q"].shape == (10, 6) and model["features"].shape == (10, 9)
        assert np.isfinite(model["q"]).all()
        assert model["flags"].tolist() == ["A" in variant, "B" in variant]
    model_file = code.with_name("model.npz")
    model_file.write_bytes(weight.read_bytes())
    archive = ROOT / "oj.zip"
    with ZipFile(archive, "w") as z:
        for path in (code, model_file):
            info = ZipInfo(path.name, (2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED)
    for file in (code, weight, archive):
        print(file.name, hashlib.sha256(file.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="AB", choices=["base", "A", "B", "AB"])
    freeze(parser.parse_args().variant)
