"""Rebuild the corridor control profiles from the supplied public-data snapshot."""

from pathlib import Path
import os, sys, tempfile, hashlib, json, subprocess, zipfile, shutil

D = Path(__file__).resolve().parent


def go():
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    manifest = json.loads((D / "inputs.json").read_bytes())
    target = json.loads((D / "novel-manifest.json").read_bytes())
    with tempfile.TemporaryDirectory(prefix="fit-", dir=D) as folder:
        w = Path(folder)
        env.update(TEMP=str(w), TMP=str(w))
        with zipfile.ZipFile(D / "inputs.zip") as z:
            for name, (size, digest) in manifest.items():
                assert Path(name).name == name
                data = z.read(name)
                assert len(data) == size and hashlib.sha256(data).hexdigest() == digest
                (w / name).write_bytes(data)
        exe = w / ("solve.exe" if os.name == "nt" else "solve")
        subprocess.run(
            [
                "g++",
                "-static",
                "-std=c++17",
                "-O3",
                "-march=haswell",
                "-ffast-math",
                "-fno-strict-aliasing",
                str(D / "generator.cpp"),
                "-o",
                str(exe),
            ],
            check=True,
            cwd=w,
            env=env,
        )
        for spec in (
            "fit2 updated 0 1070000 1 0 7.87 .995 .25 78",
            "fit2 exact 2 1090000 1 56 6.65 .995 .28 78",
        ):
            subprocess.run([str(exe), *spec.split()], check=True, cwd=w, env=env)
        shutil.copyfile(D / "bundle24.py", w / "bundle24.py")
        subprocess.run(
            [
                sys.executable,
                "-B",
                "bundle24.py",
                "novel",
                "pose=updated",
                "direct=exact",
            ],
            check=True,
            cwd=w,
            env=env,
        )
        current = json.loads((w / "novel-manifest.json").read_bytes())
        dest = D / "rebuilt.npz"
        shutil.copyfile(w / "novel.npz", dest)
        print(
            "Control table verification:",
            {k: current["files"][k] == v for k, v in target["files"].items()},
        )
        print("Archive digest:", current["sha256"])
        print("Output:", dest, flush=True)
        if current["files"] != target["files"]:
            raise RuntimeError(
                "Not bit-identical. Check the compiler, architecture and floating-point settings."
            )


if __name__ == "__main__":
    go()
