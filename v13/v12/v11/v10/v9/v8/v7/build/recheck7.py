"""Verify the V7 inference bundle without training or importing the policy.

From the extracted project run python -E -B build/recheck7.py.
After rebuilding the model outputs add --rebuilt [--skills skills7.npz].
Both modes write only build/repacked.zip, and only after all checks pass.
"""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

BUILD = Path(__file__).resolve().parent
ROOT = BUILD.parent
SRC = ROOT / "src"
OLD = ROOT / "v6" / "src"
LIMIT = 512 * 1024 * 1024


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digests(path):
    raw = path.read_bytes()
    enc = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    table = {}
    for line in raw.decode(enc).splitlines():
        if not line.strip():
            continue
        name, value = line.split()
        require(name not in table, f"Duplicate entry in {path}: {name}")
        require(re.fullmatch("[0-9a-f]{64}", value), f"Invalid SHA-256 for {name}")
        table[name] = value
    return table


def check_source():
    expected = digests(ROOT / "logs/manifest.txt")
    archive_hash = expected.pop("oj.zip")
    lines = (SRC / "manifest.txt").read_text(encoding="utf-8-sig").splitlines()
    names = sorted(s.strip() for s in lines if s.strip() and not s.lstrip().startswith("#"))
    require(names == sorted(expected), "Submission lists differ in logs/ and src/")
    require("submission.py" in names and len(names) <= 2000, "Invalid submission list")
    require(len({n.casefold() for n in names}) == len(names), "Duplicate file name")
    files = {}
    for name in names:
        require(re.fullmatch(r"[\w-]+\.(?:py|npz)", name), f"Unexpected path: {name}")
        path = SRC / name
        require(path.resolve().parent == SRC and not path.is_symlink(), f"Nonlocal {name}")
        data = path.read_bytes()
        require(sha256(data).hexdigest() == expected[name], f"Modified source: {name}")
        if name.endswith(".py"):
            compile(data, name, "exec")
        files[name] = data
    require(sum(map(len, files.values())) <= LIMIT, "Oversize uncompressed bundle")
    oj = ROOT / "oj.zip"
    if oj.exists():
        require(sha256(oj.read_bytes()).hexdigest() == archive_hash, "Different oj.zip")
    return files, archive_hash


def same(a, b, label):
    require(a.dtype == b.dtype and np.array_equal(a, b), f"Array mismatch: {label}")


def arrays_match(p, q):
    with np.load(p, allow_pickle=False) as x, np.load(q, allow_pickle=False) as y:
        require(sorted(x.files) == sorted(y.files), f"Different keys: {p}")
        for key in x.files:
            same(x[key], y[key], f"{p.name}/{key}")
    print("Matched", p.relative_to(ROOT), "to", q.relative_to(ROOT))


def inherited():
    hashes = digests(OLD.parent / "logs/manifest.txt")
    for name in ("model", "response", "special6", "skills", "gate", "values"):
        path = OLD / (name + ".npz")
        require(sha256(path.read_bytes()).hexdigest() == hashes[path.name],
                f"V6 reference mismatch: {path.name}")
        if name in ("model", "response", "special6"):
            arrays_match(path, SRC / path.name)

    with np.load(OLD / "gate.npz") as base, np.load(SRC / "gate.npz") as gate:
        require(set(gate.files) == set(base.files) | {"selected7"}, "Gate keys differ")
        indices = gate["selected7"].tolist()
        enabled = base["enabled"].copy()
        require(len(indices) == len(set(indices)) and
                all(type(i) is int and 0 <= i < len(enabled) for i in indices),
                "Invalid selected7 layout indices")
        enabled[indices] = True
        for key in base.files:
            same(enabled if key == "enabled" else base[key], gate[key], f"gate/{key}")

    with np.load(OLD / "values.npz") as base, np.load(SRC / "values.npz") as table:
        # The gate indexes the iteration order of board arrays.
        require(base.files == table.files, "Changed order or names of value arrays")
        updated = {f"{k}{i}" for k in ("q", "key", "a") for i in indices}
        for key in base.files:
            if key not in updated:
                same(base[key], table[key], f"values/{key}")
        for i in indices:
            keys, actions, q = (table[f"{s}{i}"] for s in ("key", "a", "q"))
            require(keys.ndim == 1 and keys.size and keys.shape == actions.shape == q.shape
                    and np.all(keys[1:] > keys[:-1]) and np.all((0 <= actions) & (actions < 6))
                    and np.isfinite(q).all(), f"Invalid value table for layout {i}")
    print("Verified inherited values and gates. Updated layouts", indices)

    with np.load(OLD / "skills.npz") as base, np.load(SRC / "skills.npz") as skills:
        require(sorted(base.files) == sorted(skills.files), "Skill array names differ")
        for key in base.files:
            before, after = base[key], skills[key]
            if not key.startswith("board"):
                after = after[:len(before)]
            same(before, after, f"skills/{key}")
    print("Verified V6 skill prefixes")


def rebuilt(skills):
    require(Path(skills).name == skills and skills.endswith(".npz"),
            "Use the .npz file name inside build/self7/")
    for name, rel in (("skills", "self7/" + skills), ("values", "graph7/values.npz"),
                      ("gate", "graph7/gate.npz"), ("alignment", "orbit7/alignment.npz")):
        arrays_match(BUILD / rel, SRC / (name + ".npz"))


def repack(files, expected):
    buf = BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as z:
        for name in sorted(files):
            info = ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, files[name], compress_type=ZIP_DEFLATED)
    data = buf.getvalue()
    require(len(data) <= LIMIT, "Oversize compressed bundle")
    require(sha256(data).hexdigest() == expected, "Repacked SHA-256 differs from manifest")
    with ZipFile(buf) as z:
        require(z.namelist() == sorted(files), "Unexpected ZIP entry list")
        for name in files:
            require(z.read(name) == files[name], f"Different packed bytes for {name}")
    path = BUILD / "repacked.zip"
    path.write_bytes(data)
    require(path.read_bytes() == data, "Write verification failed")
    print("Archive byte match True", len(files), "files,", len(data), "bytes,", expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuilt", action="store_true", help="Compare regenerated arrays")
    parser.add_argument("--skills", default="skills7.npz", help="File name in build/self7")
    args = parser.parse_args()
    files, expected = check_source()
    inherited()
    if args.rebuilt:
        rebuilt(args.skills)
    repack(files, expected)


if __name__ == "__main__":
    main()
