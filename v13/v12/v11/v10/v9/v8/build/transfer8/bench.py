"""Paired generated layout self coordination test."""

from pathlib import Path
import sys, os

D = Path(__file__).resolve().parent
R = D.parent.parent
sys.path[:0] = [str(D), str(R / "base"), str(R / "src")]
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from dynamics import initial, encode, step, decode
from core import kitchen, Controller, choose
from arena.maps import generate, FAMILIES
import numpy as np, time, json, concurrent.futures as cf
import exact, swarmteam, team
from functools import lru_cache

model = dict(np.load(R / "base" / "model.npz"))


def score(k, s, path, opt):
    ctrl = Controller(opt, True, True, 0)
    delivered = []
    for tick in range(400):
        a, b = path[tick] if tick < len(path) else ctrl.pair(decode(k, s, tick))
        s, d = step(k, s, a, b)
        delivered.extend([tick + 1] * d)
    return delivered


def run(job):
    family, seed, n, cands = job
    spec = generate(family, seed)
    k = kitchen(initial(spec, 0))
    opt = choose(k.vector, model)
    states = [encode(k, initial(spec, 3141590 + i + seed * 100)) for i in range(n)]
    # swap starts in odd games
    for i, z in enumerate(states):
        if i % 2:
            states[i] = (z[1], z[0]) + z[2:]
    result = dict(family=family, seed=seed, grid=spec["grid"], opt=opt, vector=k.vector)

    def test(algo, fun):
        ts = time.perf_counter()
        paths = [fun(k, x, 400, opt) for x in states]
        elapsed = time.perf_counter() - ts
        ds = [score(k, x, path, opt) for x, path in zip(states, paths)]
        result[algo] = dict(
            seconds=elapsed,
            orders=list(map(len, ds)),
            last=[d[-1] if d else None for d in ds],
            paths=[len(p) for p in paths],
        )

    if "base" in cands:
        test("base", exact.solve)
    if "source" in cands:
        test("beam", team.solve)
        test("alt", swarmteam.solve)
        test("exact", exact.solve)
    for candidate in cands:
        if candidate not in ("base", "source"):
            module = __import__(candidate)
            test(candidate, module.solve)
    return result


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--first", type=int, default=85300)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--family", nargs="+", default=FAMILIES)
    parser.add_argument("--cands", nargs="+", default=["base"])
    parser.add_argument("--out", default="report")
    args = parser.parse_args()
    jobs = [
        (f, i, args.n, args.cands)
        for i in range(args.first, args.first + args.count)
        for f in args.family
    ]
    lines = []
    with cf.ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(run, jobs):
            lines.append(row)
            print(
                row["family"],
                row["seed"],
                [
                    (n, sum(v["orders"]) / args.n, round(v["seconds"], 3))
                    for n, v in row.items()
                    if type(v) is dict
                ],
                flush=True,
            )
            (D / (args.out + ".json")).write_text(json.dumps(lines))


if __name__ == "__main__":
    main()
