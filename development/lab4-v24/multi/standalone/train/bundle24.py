"""Assemble inference arrays for individual control profiles."""

from pathlib import Path
import hashlib, json, sys
import numpy as np

D = Path(__file__).resolve().parent


def save(tag, pairs):
    manifest = {}
    out = {}
    for pair in pairs:
        label, src = pair.split("=")
        for suffix, ext in (("", ".data"), ("_finish", ".end")):
            file = D / (src + ext)
            if not file.exists() and suffix:
                continue
            data = np.fromfile(file, "u8,u4,u4")
            assert np.min(data["f1"]) >= 0 and np.max(data["f1"]) < 6
            assert np.all(data["f0"][1:] > data["f0"][:-1])
            out["k_" + label + suffix] = np.ascontiguousarray(data["f0"])
            out["a_" + label + suffix] = data["f1"].astype("u1")
            manifest[label + suffix] = [
                file.name,
                len(data),
                hashlib.sha256(file.read_bytes()).hexdigest(),
            ]
    path = D / (tag + ".npz")
    np.savez_compressed(path, **out)
    print(path.name, path.stat().st_size, len(out), sum(a.nbytes for a in out.values()))
    (D / (tag + "-manifest.json")).write_text(
        json.dumps(
            dict(files=manifest, sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
            indent=1,
        )
    )


if __name__ == "__main__":
    save(sys.argv[1], sys.argv[2:])
