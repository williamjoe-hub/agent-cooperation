"""Verify candidate joint paths and keep all improving start poses."""

from pathlib import Path
import numpy as np, json, argparse, time
from retime import build, coverage, recheck
from core import kitchen
from coord import load_library
from offline import ROOT, MAPS
from dynamics import initial, step
from concurrent.futures import ProcessPoolExecutor


def variant(job):
    idx, rows, old = job
    k = kitchen(initial(MAPS[idx], 0))
    t = time.perf_counter()
    arr = {key: val.copy() for key, val in old.items()}
    options = []
    seen = set()
    for r in rows:
        s = tuple(r["start"])
        actions = [int(p) * 6 + int(q) for p, q in zip(r["path"][::2], r["path"][1::2])]
        ds = r["times"]
        for z, cmd in (
            (s, actions),
            (s[::-1], [(x % 6) * 6 + x // 6 for x in actions]),
        ):
            if (z, tuple(cmd)) in seen:
                continue
            seen.add((z, tuple(cmd)))
            if recheck(k, z, cmd) == ds:
                options.append((z, ds, cmd))
    num, quota, finish = build(idx, arr, options)
    print(idx, len(rows), len(options), num, quota, finish, flush=True)
    return (
        arr,
        dict(
            index=idx,
            attempts=len(rows),
            verified=len(options),
            added=num,
            quota=quota,
            finish=finish,
            seconds=time.perf_counter() - t,
        ),
    )


def main(args):
    t = time.perf_counter()
    data = dict(np.load(ROOT / "v4/src/skills.npz"))
    tasks = []
    groups = {}
    for name in args.logs:
        logs = json.loads((ROOT / "logs" / f"{name}.json").read_bytes())
        for record in logs if type(logs) == list else logs["results"]:
            groups.setdefault(record["index"], []).extend(record["entries"])
    for idx, rows in groups.items():
        if idx not in args.maps or not rows:
            continue
        sub = {k: v for k, v in data.items() if k.endswith(str(idx))}
        tasks.append((idx, rows, sub))
    result = []
    with ProcessPoolExecutor(args.workers) as pool:
        for arr, rec in pool.map(variant, tasks):
            data.update(arr)
            result.append(rec)
    new = ROOT / "build" / f"{args.name}.npz"
    np.savez_compressed(new, **data)
    if args.audit:
        for rec in result:
            idx = rec["index"]
            ob = initial(MAPS[idx], 0)
            k = kitchen(ob)
            for key, path in [("before", ROOT / "v4/src/skills.npz"), ("after", new)]:
                rec[key] = coverage(
                    k,
                    load_library(path)[tuple(map(tuple, ob["objects"]))],
                    rec["quota"],
                )
            print(idx, rec["before"], rec["after"], flush=True)
    (ROOT / "logs" / f"{args.name}.json").write_text(
        json.dumps(
            dict(params=vars(args), results=result, seconds=time.perf_counter() - t),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--logs", nargs="+", default=["schedules", "improve"])
    p.add_argument("--maps", type=int, nargs="+", default=[7, 9])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--name", default="candidate")
    p.add_argument("--audit", action="store_true")
    main(p.parse_args())
