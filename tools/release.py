"""Verify a checkout or rebuild a submission ZIP offline. Requires Python 3.11+."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "development"


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(ok, message):
    if not ok:
        raise SystemExit(message)


def snapshot(name):
    if name != "palma":
        cfg = read(DEV / "versions.json")[name]
        return DEV / name, cfg, read(DEV / name / "files.json")
    meta = read(ROOT / "package.json")
    cfg = dict(sha256=meta["archive"], bytes=meta["size"], count=meta["count"],
               date=[2026, 12, 29, 0, 0, 0], system=0, attributes=0o100644 << 16)
    check(cfg["sha256"] == (ROOT / "SHA256SUMS").read_text().split()[0], "Manifest mismatch")
    return ROOT, cfg, meta["files"]


def members(root):
    src = root / "src"
    paths = sorted(p for p in src.iterdir() if p.name != "__pycache__")
    for p in paths:
        check(p.is_file() and not p.is_symlink() and p.suffix in (".py", ".npz"),
              f"Unexpected entry in src/ — {p.name}")
        if p.suffix == ".py":
            compile(p.read_bytes(), p.name, "exec")
    check(any(p.name == "submission.py" for p in paths), "Missing submission.py")
    return {p.name: digest(p.read_bytes()) for p in paths}


def packed(root, cfg, hashes):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name in sorted(hashes):
            info = zipfile.ZipInfo(name, tuple(cfg["date"]))
            info.create_system = cfg["system"]
            info.external_attr = cfg["attributes"]
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, (root / "src" / name).read_bytes(), compresslevel=6)
    return buf.getvalue()


def verify(data, hashes):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        check(sorted(z.namelist()) == sorted(hashes), "ZIP file list mismatch")
        for name, sha in hashes.items():
            check(digest(z.read(name)) == sha, f"ZIP content mismatch — {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", choices=["palma", *read(DEV / "versions.json")], default="palma")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--rebuild", type=Path, metavar="ZIP", help="Rebuild the frozen ZIP")
    mode.add_argument("--custom", type=Path, metavar="ZIP", help="Package edited src/ as a new candidate")
    args = ap.parse_args()
    root, cfg, expected = snapshot(args.baseline)
    hashes = members(root)
    if not args.custom:
        diff = sorted(k for k in set(expected) | set(hashes) if expected.get(k) != hashes.get(k))
        check(not diff, f"Changed files — {diff}")
        check(len(hashes) == cfg["count"], "Unexpected file count")
    dst = args.custom or args.rebuild
    if dst:
        check(dst.suffix.lower() == ".zip" and not dst.exists(), "Choose a new .zip output path")
        data = packed(root, cfg, hashes)
    else:
        path = root / "oj.zip"
        check(path.is_file() and path.stat().st_size > 1024,
              "Missing archive or LFS pointer. Run git lfs pull or use --rebuild dist/oj.zip")
        data = path.read_bytes()
    sha = digest(data)
    verify(data, hashes)
    if not args.custom:
        check(sha == cfg["sha256"] and len(data) == cfg["bytes"],
              f"Entries match but ZIP encoding differs ({sha}). Use the published original.")
    if dst:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("xb") as out:
            out.write(data)
    print("custom" if args.custom else args.baseline, len(hashes), "files,", len(data), "bytes,", sha)


if __name__ == "__main__":
    main()
