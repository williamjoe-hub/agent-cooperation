"""Pack the current src/manifest.txt snapshot without changing the model."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
LIMIT = 512 * 1024 * 1024


def manifest():
    lines = (SRC / "manifest.txt").read_text(encoding="utf-8-sig").splitlines()
    files = sorted(s.strip() for s in lines if s.strip() and not s.lstrip().startswith("#"))
    if "submission.py" not in files or len(files) > 2000:
        raise ValueError("Expected root submission.py and at most 2000 files")
    if len({name.casefold() for name in files}) != len(files):
        raise ValueError("Duplicate manifest entries")
    for name in files:
        path = PurePosixPath(name)
        if (path.is_absolute() or not path.parts or ".." in path.parts or str(path) != name
                or "\\" in name or ":" in name or "__pycache__" in path.parts):
            raise ValueError(f"Invalid manifest entry: {name!r}")
        file = SRC / name
        if not file.is_file() or file.is_symlink() or not file.resolve().is_relative_to(SRC):
            raise ValueError(f"Missing or nonlocal file: {name}")
    if sum((SRC / name).stat().st_size for name in files) > LIMIT:
        raise ValueError("Expanded package exceeds 512 MiB")
    return files


def freeze(archive=ROOT / "oj.zip"):
    files = manifest()
    temp = archive.with_suffix(archive.suffix + ".tmp")
    with ZipFile(temp, "w") as z:
        for name in files:
            data = (SRC / name).read_bytes()
            if name.endswith(".py"):
                compile(data, name, "exec")
            info = ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED)
            print(name, hashlib.sha256(data).hexdigest())
    if temp.stat().st_size > LIMIT:
        raise ValueError("Compressed package exceeds 512 MiB")
    temp.replace(archive)
    print(archive.name, hashlib.sha256(archive.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, default=ROOT / "oj.zip")
    freeze(parser.parse_args().zip)
