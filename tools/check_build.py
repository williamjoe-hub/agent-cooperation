"""Check Gale's full assembly from Summit and the frozen development inputs."""
import sys

from release import DEV, ROOT, check, digest, read, snapshot


def main():
    check(__debug__, "Run without -O so the build's internal assertions are enabled")
    v26, config, _ = snapshot("lab4-v26")
    base = v26 / "oj.zip"
    check(base.is_file(), "First run python tools/release.py --baseline lab4-v26 "
          "--rebuild development/lab4-v26/oj.zip")
    expected = read(DEV / "gale" / "package.json")
    check(digest(base.read_bytes()) == config["sha256"] == expected["anchor"], "Wrong V26 base")
    build = DEV / "lab4-v27" / "build"
    for stem in ("stage28", "publish28"):
        check(digest((build / f"{stem}.py").read_bytes()) == expected[stem], f"Changed {stem}")
    sys.path.insert(0, str(build))
    from publish28 import GALE, protocol

    files, edits = protocol(GALE)
    check({k: digest(v) for k, v in files.items()} == expected["files"], "Assembly mismatch")
    check(edits == expected["sources"], "Overlay manifest mismatch")
    print(f"Gale matches all {len(files)} files, including {len(edits)} changes to Summit.")


if __name__ == "__main__":
    main()
