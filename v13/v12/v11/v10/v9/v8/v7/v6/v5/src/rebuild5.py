"""Re-run V5 training backups on the supplied public experience. Never edits src/."""

from pathlib import Path
import numpy as np, zipfile, argparse, hashlib, subprocess, sys
from freeze import freeze, manifest
from select5 import combine

R = Path(__file__).resolve().parents[1]
S = R / "src"
B = R / "build"


def run(*args):
    subprocess.run([sys.executable, "-B", "-E", *args], cwd=R, check=True)


def identical(p, q):
    with np.load(p, allow_pickle=False) as a, np.load(q, allow_pickle=False) as b:
        assert set(a.files) == set(b.files)
        for k in a.files:
            assert a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]), (q, k)
    print("Arrays match", q.name)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(quick):
    B.mkdir(exist_ok=True)
    actual = dict(
        line.split()
        for line in (R / "logs/manifest.txt")
        .read_text(encoding="utf-8-sig")
        .splitlines()
    )
    expected = actual.pop("oj.zip")
    assert sorted(actual) == manifest()
    for f, h in actual.items():
        assert sha(S / f) == h, f
    for n in ["model", "response"]:
        identical(R / "v4/src" / f"{n}.npz", S / f"{n}.npz")
    if not quick:
        run(
            "src/improved_library.py",
            "--maps",
            "9",
            "7",
            "--audit",
            "--name",
            "rebuilt",
        )
        identical(B / "rebuilt.npz", S / "skills.npz")
        for prog, tag, discount, logs in [
            ("make_values", "baseq", "0.982", ["roll"]),
            ("make_values", "longq", "0.994", ["roll", "extraq"]),
            ("chance", "chanceq", "0.986", ["roll", "extraq"]),
        ]:
            run(
                f"src/{prog}.py",
                "--workers",
                "4",
                "--audit",
                "--name",
                tag,
                "--discount",
                discount,
                "--logs",
                *logs,
            )
        identical(B / "baseq.npz", R / "v4/src/values.npz")
        combine(B)
        for tag in ("values", "gate"):
            identical(B / f"{tag}.npz", S / f"{tag}.npz")
        run("src/audit_values.py")
    archive = B / "repacked.zip"
    freeze(archive)
    with zipfile.ZipFile(archive) as z:
        assert sorted(z.namelist()) == sorted(actual)
        for name, h in actual.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == h
    print("Archive byte match", sha(archive) == expected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    main(p.parse_args().quick)
