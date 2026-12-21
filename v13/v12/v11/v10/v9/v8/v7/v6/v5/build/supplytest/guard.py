"""Keep the V5 stall rule until one actual delivery is observed, then use pot-only timing."""

from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import json, time, hashlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check


def delivered_first(actor, z):
    k, i = actor.k, actor.i
    prev = getattr(actor, "previous_supply", None)
    actor.previous_supply = z
    if prev and prev[3 - i] == 9 and z[3 - i] == 1:
        pose = prev[1 - i]
        target = pose // 4 + (-k.w, k.w, 1, -1)[pose % 4]
        if target in k.goals:
            actor.delivered = True
    if not getattr(actor, "delivered", False):
        return check.hatch.provision(actor, z)
    return original(actor, z)


original = check.variant
check.variant = delivered_first

if __name__ == "__main__":
    offset = 1365021
    modes = ["base", "pot13", "pot10", "pot16"]
    work = [(s, offset, 12, modes) for s in [2, 8, *range(47100, 47110)]]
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
        n=12,
        modes=modes,
        hashes={
            str(p.relative_to(check.ROOT).as_posix()): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in [
                Path(__file__).resolve(),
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
    (HERE / "guard.json").write_text(json.dumps(data, indent=2), encoding="utf8")
