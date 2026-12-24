"""Recheck the slowest V7 batches and conditions on one Windows logical CPU.

python -E -B build/runtime7.py --smoke  runs two steps without writing results.
python -E -B build/runtime7.py          verifies all selected 16-episode rounds.
"""

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V6 = ROOT / "v6"
LOG = ROOT / "logs"
ZIP = ROOT / "oj.zip"
HARNESS = V6 / "build/runtime6/check.py"
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(HERE))
import evaluate7 as evaluator  # Loads the fixed V6 simulator and partner modules.
import recheck7
import numpy as np
from cold import N, HORIZON, LIMITS, file_hash
from arena.common import write_json


def load_harness():
    """Keep the old harness's own __file__ for its isolated -I child process."""
    spec = importlib.util.spec_from_file_location("v6_pinned_replay", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.ROOT == V6
    return module


def design(suite, specs):
    """Reconstruct exactly the three seed schedules in evaluate7.py."""
    ev = evaluator.ev
    for i, spec in enumerate(specs):
        seeds = ev.seed_config(i + (2001 if suite == "zoo7" else 0), spec)
        if suite == "neural7":
            for name in ("env_seeds", "seeds0", "seeds1"):
                seeds[name] = [s + 17_000_000 for s in seeds[name]]
            pairs = [("neural", 0), ("neural", 1)]
        elif suite == "zoo7":
            partners = ("rush", "team", "hold") if i < 10 else ("team", "hold")
            pairs = [("self", -1)] + [(p, r) for p in partners for r in (0, 1)]
        else:
            assert suite == "rules7"
            pairs = ev.conditions("final")
        for partner, role in pairs:
            yield spec, dict(map=spec["id"], family=spec["family"], split=spec["split"],
                             policy="final", partner=partner, role=role, **seeds)


def validate(suite, data, specs, archive, hashes, evaluator_files):
    assert data["version"] == "v7" and data["suite"] == "final"
    assert data["episodes"] == N and data["horizon"] == HORIZON
    assert data["archive"] == archive and data["hashes"] == hashes
    assert data["evaluator"] == evaluator_files and data["maps"] == specs
    rows = data["rows"]
    assert len(rows) == {"zoo7": 120, "neural7": 20, "rules7": 140}[suite]
    for (spec, ref), row in zip(design(suite, specs), rows, strict=True):
        assert all(row[k] == v for k, v in ref.items()), (suite, ref["map"], ref["partner"])
        orders = row["orders"]
        assert len(orders) == N and all(type(x) is int and x >= 0 for x in orders)
        assert row["mean"] == sum(orders) / N
        assert 0 <= row["max_batch_seconds"] <= row["act_seconds"] < math.inf
        yield spec, row


def select(cells):
    assert len(cells) == 280
    winners = {}
    for metric in ("max_batch_seconds", "act_seconds"):
        key = max(cells, key=lambda k: cells[k][3][metric])
        winners.setdefault(key, []).append(metric)
    return [(*cells[key], metrics) for key, metrics in winners.items()]


def candidates(archive, hashes):
    inputs = {p.name: file_hash(p) for p in (V6 / "src/benchmark.py", HERE / "evaluate7.py")}
    designs = {"zoo7": evaluator.z.plan(), "neural7": evaluator.ev.maps_for("quick"),
               "rules7": evaluator.ev.maps_for("final")}
    sources, cells = {}, {}
    for suite, specs in designs.items():
        path = LOG / (suite + ".json")
        sha = sources[suite] = file_hash(path)
        data = json.loads(path.read_bytes())
        assert sha == file_hash(path)
        for spec, row in validate(suite, data, specs, archive, hashes, inputs):
            key = suite, row["map"], row["partner"], row["role"]
            assert key not in cells
            cells[key] = suite, sha, spec, row
    return sources, select(cells)


def run(smoke):
    assert N == 16 and HORIZON == 400
    runtime = load_harness()
    files, archive = recheck7.check_source()
    hashes = evaluator.check()
    if smoke:
        spec = evaluator.ev.maps_for("quick")[0]
        row = dict(map=spec["id"], partner="rush", role=0, **evaluator.ev.seed_config(2001, spec))
        sources, jobs = {}, [("smoke", None, spec, row, [])]
    else:
        sources, jobs = candidates(archive, hashes)
    script = Path(__file__).resolve()
    report = dict(archive_sha256=archive, script_sha256=file_hash(script),
                  harness_sha256=file_hash(HARNESS), sources=sources,
                  python=platform.python_version(), numpy=np.__version__, limits=LIMITS, rows=[])
    with TemporaryDirectory(prefix="singlecpu7-") as tmp:
        folder = Path(tmp).resolve()
        with ZipFile(ZIP) as z:
            assert sorted(z.namelist()) == sorted(files)
            z.extractall(folder)
        assert all((folder / p).read_bytes() == b for p, b in files.items())
        for job in jobs:
            row = runtime.replay(folder, job, 2 if smoke else HORIZON, os.environ.copy())
            assert smoke or row["orders_verified"]
            report["rows"].append(row)
    assert file_hash(ZIP) == archive and evaluator.check() == hashes
    assert file_hash(script) == report["script_sha256"]
    assert file_hash(HARNESS) == report["harness_sha256"]
    if not smoke:
        assert all(file_hash(LOG / (n + ".json")) == h for n, h in sources.items())
        write_json(LOG / "runtime7.json", report)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Two-step check without saving a log")
    run(parser.parse_args().smoke)
