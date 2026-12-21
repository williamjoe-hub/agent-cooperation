"""Rerun archived V5 weak-partner episodes without changing any maps or seeds."""

import heldout as h
from blind import run
from arena.common import read_json, write_json, digest
import evaluate as ev
from pathlib import Path
import time, argparse

R = h.ROOT
V = R / "v5"
sets = ("heldout-current", "blind", "independent")
fields = (
    "map",
    "partner",
    "role",
    "env_seeds",
    "seeds0",
    "seeds1",
    "swap_starts",
    "random_spawn",
    "family",
    "policy",
)


def original():
    hashes = h.fingerprint(V / "src")
    jobs = []
    for name in sets:
        d = read_json(V / "logs" / f"{name}.json")
        key = {"blind": "current", "independent": "v5"}.get(name)
        rows = d["versions"][key]["rows"] if key else d["rows"]
        tag = (
            d["agents"]["v5"]
            if name == "independent"
            else d["sha256"][key]
            if key
            else d["sha256"]
        )
        assert hashes == tag
        for i, spec in enumerate(d["maps"]):
            g = [r for r in rows if r["map"] == spec["id"]]
            assert len(g) == (2 if not key else 5)
            jobs.append((name, i, spec, g))
    return jobs


def run_one(args):
    name, i, spec, ref, hashes = args
    if name == "heldout-current":
        _, rows = h.trial((i, spec, h.SRC, hashes))
    else:
        _, _, rows = run(
            (i + (20 if name == "independent" else 0), spec, "current", h.SRC, hashes)
        )
    for a, b in zip(ref, rows, strict=True):
        assert all(a[k] == b[k] for k in fields)
    return name, i, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--no-cache", action="store_true")
    a = p.parse_args()
    jobs = original()
    hashes = h.fingerprint(h.SRC)
    testhash = {n: ev.sha(h.SRC / n) for n in ("blind.py", "heldout.py", "legacy6.py")}
    sources = {n: ev.sha(V / "logs" / f"{n}.json") for n in sets}
    dest = R / "build/bench6" / digest([hashes, sources, testhash])[:20]
    dest.mkdir(parents=True, exist_ok=True)
    since = time.perf_counter()
    records = {}
    todo = []
    for n, i, spec, ref in jobs:
        path = dest / f"{n}{i}.json"
        if path.exists() and not a.no_cache:
            d = read_json(path)
            assert digest(d["rows"]) == d["sha256"]
            records[n, i] = d["rows"]
        else:
            todo.append((n, i, spec, ref, hashes))
    if todo:
        with h.mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
            for n, i, rows in pool.imap_unordered(run_one, todo, chunksize=1):
                records[n, i] = rows
                write_json(dest / f"{n}{i}.json", dict(rows=rows, sha256=digest(rows)))
                print(
                    n,
                    i,
                    len(records),
                    round(time.perf_counter() - since, 1),
                    flush=True,
                )
    assert h.fingerprint(h.SRC) == hashes
    suites = {n: sum([records[n, i] for i in range(10)], []) for n in sets}
    write_json(
        R / "logs/legacy6.json",
        dict(
            hashes=hashes,
            sources=sources,
            tests=testhash,
            workers=a.workers,
            seconds=time.perf_counter() - since,
            cached=len(jobs) - len(todo),
            suites=suites,
        ),
    )


if __name__ == "__main__":
    main()
