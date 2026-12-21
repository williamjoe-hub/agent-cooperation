"""Windows. Python -B build/runtime6/check.py. Only isolated child pins itself."""

from pathlib import Path
from time import perf_counter, process_time
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import ctypes as c
import os
import sys
import json
import subprocess
import platform
import argparse
import math

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "src"


def pin(verify=None):
    kernel = c.WinDLL("kernel32", use_last_error=True)
    self_handle = c.c_void_p(-1)
    current, system = c.c_size_t(), c.c_size_t()
    get = kernel.GetProcessAffinityMask
    assert get(self_handle, c.byref(current), c.byref(system))
    if verify is not None:
        assert current.value == 1 << verify
        return verify
    mask = 1 << (current.value.bit_length() - 1)
    assert kernel.SetProcessAffinityMask(self_handle, c.c_size_t(mask))
    assert get(self_handle, c.byref(current), c.byref(system))
    assert current.value == mask
    return mask.bit_length() - 1


def memory():
    class Mem(c.Structure):
        _fields_ = [("cb", c.c_ulong), ("faults", c.c_ulong)] + [
            ("i" + str(i), c.c_size_t) for i in range(8)
        ]

    m = Mem()
    m.cb = c.sizeof(m)
    assert c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1), c.byref(m), m.cb)
    return m.i0 / (1 << 20), m.i7 / (1 << 20)


def child(folder):
    cpu = pin()
    sys.path.insert(0, str(folder))
    cfg, steps = json.loads(input())
    t, tc = perf_counter(), process_time()
    import submission

    agents = {}
    for role, seeds in cfg:
        agent = submission.Agent(str(folder))
        agent.reset(seeds, role)
        agents[role] = agent
    load = [perf_counter() - t, process_time() - tc]
    assert Path(submission.__file__).resolve().parent == folder
    calls = []
    for step in range(steps):
        states = json.loads(input())
        outputs = [[], []]
        for role, agent in agents.items():
            t, tc = perf_counter(), process_time()
            outputs[role] = agent.act_batch(states)
            calls.append([perf_counter() - t, process_time() - tc, step, role])
            assert (
                type(outputs[role]) is list
                and len(outputs[role]) == 16
                and all(type(a) is int and 0 <= a < 6 for a in outputs[role])
            )
        print(json.dumps(outputs), flush=True)
    assert "jax" not in sys.modules and pin(cpu) == cpu
    peak, page = memory()
    stats = dict(
        logical_cpu=cpu,
        peak_working_set_mib=peak,
        peak_pagefile_mib=page,
        calls=len(calls),
    )
    for i, label in enumerate(("wall", "cpu")):
        longest = max(calls, key=lambda a: a[i])
        stats[label] = dict(
            load=load[i],
            batch=longest[i],
            step=longest[2],
            role=longest[3],
            condition=sum(v[i] for v in calls),
        )
    print(json.dumps(stats), flush=True)


def candidates(hashes):
    """Validate the complete snapshots before comparing times across suites."""
    import evaluate as ev
    import legacy6 as legacy
    import zoo_eval as zoo
    from cold import file_hash

    cells = {}
    sources = {}
    for suite in ("zoo-v6", "legacy6", "final"):
        path = ROOT / "logs" / (suite + ".json")
        sha = sources[suite] = file_hash(path)
        data = json.loads(path.read_bytes())
        assert file_hash(path) == sha
        if suite == "legacy6":
            assert data["hashes"] == legacy.h.fingerprint(SRC)
            assert data["sources"] == {
                n: ev.sha(ROOT / "v5/logs" / (n + ".json")) for n in legacy.sets
            }
            assert set(data["suites"]) == set(legacy.sets)
            assert sum(map(len, data["suites"].values())) == 120
            groups = [
                (n, spec, refs, data["suites"][n])
                for n, _, spec, refs in legacy.original()
            ]
        else:
            if suite == "zoo-v6":
                assert data["version"] == "v6" and data["hashes"] == zoo.freeze(SRC)
                assert data["maps"] == zoo.plan() and len(data["rows"]) == 120
            else:
                assert data["sha256"] == {"src/" + k: v for k, v in hashes.items()}
                assert data["maps"] == ev.maps_for("final") and len(data["rows"]) == 140
            groups = []
            for i, spec in enumerate(data["maps"]):
                if suite == "zoo-v6":
                    names = ("rush", "team", "hold") if i < 10 else ("team", "hold")
                    pairs = [("self", -1)] + [(p, r) for p in names for r in (0, 1)]
                else:
                    pairs = ev.conditions("final")
                cfg = ev.seed_config(i + (2001 if suite == "zoo-v6" else 0), spec)
                refs = [
                    dict(
                        map=spec["id"],
                        family=spec["family"],
                        policy="final",
                        partner=p,
                        role=r,
                        **cfg,
                    )
                    for p, r in pairs
                ]
                groups.append((suite, spec, refs, data["rows"]))
        for name, spec, refs, rows in groups:
            matched = {
                (r["partner"], r["role"]): r for r in rows if r["map"] == spec["id"]
            }
            assert len(matched) == len(refs)
            for ref in refs:
                row = matched[ref["partner"], ref["role"]]
                assert all(row[k] == ref[k] for k in legacy.fields)
                assert len(row["orders"]) == 16
                assert 0 <= row["max_batch_seconds"] <= row["act_seconds"] < math.inf
                key = (name, row["map"], row["partner"], row["role"])
                assert key not in cells
                cells[key] = (name, sha, spec, row)
    assert len(cells) == 380
    winners = {}
    for metric in ("max_batch_seconds", "act_seconds"):
        key = max(cells, key=lambda k: cells[k][3][metric])
        winners.setdefault(key, []).append(metric)
    return sources, [(*cells[key], metrics) for key, metrics in winners.items()]


def partner(row, side):
    """Recreate the external teammate only in the unpinned simulator process."""
    import numpy as np
    from policy_lib import greedy

    name = row["partner"]
    seeds = row[f"seeds{side}"].copy()
    if name in ("balanced", "delivery", "patient"):
        rngs = [np.random.default_rng(s) for s in seeds]
        return lambda obs: [
            greedy(o, side, r, name) for o, r in zip(obs, rngs, strict=True)
        ]
    import heldout as h

    paths = sys.path.copy()
    # Each library binds to a different frozen version of the controller.
    for mod in ("partner6", "core", "cross", "dynamics", "neural_partner"):
        sys.modules.pop(mod, None)
    try:
        if name == "neural":
            base = h.V3
            sys.path.insert(0, str(base))
            from neural_partner import Neural

            actor = Neural(ROOT, h.TEMP, h.NOISE)
        else:
            assert name in ("rush", "team", "hold")
            base = ROOT / "v5/src"
            sys.path[:0] = [str(ROOT / "build/zoo6"), str(base)]
            from partner6 import Partner

            actor = Partner(name)
        for mod in (
            ("core", "dynamics") if name == "neural" else ("core", "dynamics", "cross")
        ):
            assert Path(sys.modules[mod].__file__).resolve().parent == base
        actor.reset(seeds, side)
        return actor.act_batch
    finally:
        sys.path[:] = paths


def replay(folder, job, steps, env):
    import numpy as np
    from arena.engine import Engine
    from cold import N, LIMITS

    suite, sha, spec, row, keys = job
    roles = (0, 1) if row["role"] == -1 else (row["role"],)
    cfg = [[i, row[f"seeds{i}"]] for i in roles]
    print("Starting", suite, row["map"], row["partner"], row["role"], keys, flush=True)
    engine = Engine(spec)
    obs = engine.reset(row)
    totals = np.zeros(N)
    if len(roles) == 1:
        other = 1 - roles[0]
        teammate = partner(row, other)
    cmd = [
        sys.executable,
        "-I",
        "-B",
        str(Path(__file__).resolve()),
        "--child",
        str(folder),
    ]
    with subprocess.Popen(
        cmd,
        cwd=folder,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stdin=subprocess.PIPE,
    ) as proc:
        print(json.dumps([cfg, steps]), file=proc.stdin, flush=True)
        for _ in range(steps):
            print(json.dumps(obs), file=proc.stdin, flush=True)
            actions = json.loads(proc.stdout.readline())
            if len(roles) == 1:
                actions[other] = teammate(obs)
            obs, rewards, _ = engine.step(*actions)
            totals += rewards
        stats = json.loads(proc.stdout.readline())
        assert proc.wait() == 0 and stats["calls"] == steps * len(roles)
    orders = totals.tolist()
    if keys and orders != row["orders"]:
        raise ValueError((suite, row["map"], orders, row["orders"]))
    stats.update(
        suite=suite,
        source_sha256=sha,
        keys=keys,
        map=row["map"],
        role=row["role"],
        partner=row["partner"],
        steps=steps,
        orders=list(map(int, orders)),
        orders_verified=bool(keys),
        original_seconds={k: row[k] for k in keys},
        alerts=[k for k, v in LIMITS.items() if stats["wall"][k] > v],
    )
    print(json.dumps(stats), flush=True)
    return stats


def run(smoke):
    sys.path.insert(0, str(SRC))
    from cold import file_hash, ZIP, N, HORIZON, LIMITS
    from freeze import manifest
    import evaluate as ev
    import numpy as np

    assert N == 16 and HORIZON == 400
    archive_hash = file_hash(ZIP)
    hashes = dict(
        line.split()
        for line in (ROOT / "logs/manifest.txt")
        .read_text(encoding="utf-8-sig")
        .splitlines()
    )
    assert hashes.pop("oj.zip") == archive_hash
    assert hashes == {n: file_hash(SRC / n) for n in manifest()}
    script = Path(__file__).resolve()
    if smoke:
        spec = ev.maps_for("quick")[0]
        row = dict(map=spec["id"], partner="rush", role=0, **ev.seed_config(0, spec))
        sources, jobs = {}, [("smoke", None, spec, row, [])]
    else:
        sources, jobs = candidates(hashes)
    report = dict(
        archive_sha256=archive_hash,
        script_sha256=file_hash(script),
        sources=sources,
        python=platform.python_version(),
        numpy=np.__version__,
        limits=LIMITS,
        rows=[],
    )
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    with TemporaryDirectory(prefix="singlecpu6-") as tmp:
        folder = Path(tmp).resolve()
        with ZipFile(ZIP) as z:
            assert sorted(z.namelist()) == manifest()
            z.extractall(folder)
        assert all(file_hash(folder / f) == h for f, h in hashes.items())
        for job in jobs:
            report["rows"].append(replay(folder, job, 2 if smoke else HORIZON, env))
    assert (
        file_hash(ZIP) == archive_hash and file_hash(script) == report["script_sha256"]
    )
    if not smoke:
        assert all(
            file_hash(ROOT / "logs" / (n + ".json")) == sha
            for n, sha in sources.items()
        )
        (HERE / "results.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument(
        "--smoke", action="store_true", help="Two steps on a public map, no result file"
    )
    flags.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child(args.child)
    else:
        run(args.smoke)
