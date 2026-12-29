"""Fresh starts on the same maps for the guarded ten-step candidate."""

from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import json, time, hashlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guard
from guard import check

if __name__ == "__main__":
    offset = 2045180
    modes = ["base", "pot10"]
    work = [(s, offset, 16, modes) for s in [2, 8, *range(47100, 47110)]]
    start = time.perf_counter()
    with ProcessPoolExecutor(4) as pool:
        rows = sum(pool.map(check.evaluate, work), [])
    summary = check.summary(rows, modes)
    for name in modes[1:]:
        base = [r["orders"] for r in rows if r["tag"] == "base"]
        test = [r["orders"] for r in rows if r["tag"] == name]
        assert [x == 0 for x in base] == [x == 0 for x in test]
    data = dict(
        offset=offset,
        n=16,
        modes=modes,
        hashes={
            str(p.relative_to(check.ROOT).as_posix()): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in [
                Path(__file__).resolve(),
                HERE / "guard.py",
                HERE / "check.py",
                check.ROOT / "src/hatch.py",
                check.ROOT / "logs/neural_partner.npz",
                check.ROOT / "logs/manifest.txt",
            ]
        },
        rows=rows,
        summary=summary,
        seconds=time.perf_counter() - start,
    )
    (HERE / "confirm.json").write_text(json.dumps(data, indent=2), encoding="utf8")
