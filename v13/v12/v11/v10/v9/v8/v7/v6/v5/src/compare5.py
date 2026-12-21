"""Generate an offline V4/V5 paired replay. Validate every stored transition."""

from build_replay import scene
from core import kitchen
from dynamics import initial, encode, decode, step
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(source, trace):
    data = json.loads(trace.read_bytes())
    raw = source / "logs/heldout-current.json"
    assert sha(raw) == data["original_sha256"]
    row = data["rows"][1]
    i = data["episode_index"]
    assert row["role"] == 1 and row["env_seeds"][i] == 97008001
    assert data["input_sha256"] == json.loads(raw.read_bytes())["sha256"]
    for f, s in data["input_sha256"]["agent"].items():
        assert sha(source / "src" / f) == s
    frames = data["frames"]
    k = kitchen(frames[0]["obs"])
    z = encode(k, frames[0]["obs"])
    for t, frame in enumerate(frames):
        assert frame["obs"]["step"] == t and z == encode(k, frame["obs"])
        z, r = step(k, z, *frame["actions"])
        assert r == frame["orders"]
    assert len(frames) == 400
    terminal = decode(k, z, 400)
    if "terminal" in data:
        assert z == encode(k, data["terminal"])
    return scene(
        dict(spec=data["spec"], episode=i, row=row, frames=frames, terminal=terminal)
    ), row


def main():
    old, u = read(ROOT / "v4", ROOT / "v4/build/trace/replay-97008001.json")
    new, v = read(ROOT, ROOT / "logs/trace5.json")
    for entry in (
        "map",
        "role",
        "env_seeds",
        "seeds0",
        "seeds1",
        "swap_starts",
        "random_spawn",
    ):
        assert u[entry] == v[entry]
    assert old["total"] == 0 and new["total"] == 7
    assert old["grid"] == new["grid"]
    for i in (0, 1):
        for attr in ("x", "y", "dir", "item"):
            assert old["frames"][0]["p"][i][attr] == new["frames"][0]["p"][i][attr]
    text = json.dumps([old, new], ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    (ROOT / "build" / "scenes5.json").write_text(text, encoding="utf8")
    template = ROOT / "src/compare.template.html"
    if template.is_file():
        html = template.read_text(encoding="utf-8-sig")
        assert html.count("/*SCENES*/") == 1
        (ROOT / "compare.html").write_text(
            html.replace("/*SCENES*/", text), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
