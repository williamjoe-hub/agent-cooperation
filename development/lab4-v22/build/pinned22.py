"""Replay selected fresh conditions from a ZIP on one Windows logical CPU.

Run python -E -B build/pinned22.py after run22.py src fresh.
Pass --base to validate V19 against its own archive and logs.
Only the isolated child is pinned. The simulator and peers run in the parent.
"""
import argparse
import importlib.util
import math
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from lab22 import D, R, V, Z, freeze, layouts, np, peer, read, save, sha
import evaluate as ev
from cold import HORIZON, LIMITS, N

HARNESS = V / "build/runtime6/check.py"
TARGET = {"multiroom", "bottleneck", "handoff"}


def fresh_partner(row, side):
    assert row["partner"] in ("delta", "kiwi", "bronze")
    other = peer(row["partner"])
    other.reset(row[f"seeds{side}"].copy(), side)
    return other.act_batch


def load_harness():
    spec = importlib.util.spec_from_file_location("isolated_replay", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.ROOT == V and module.__file__ == str(HARNESS)
    module.partner = fresh_partner
    return module


def validate(data, source_hash):
    plan = read(D / "design.json")
    assert data["suite"] == "fresh" and data["archive"] == source_hash
    assert data["script"] == sha(D / "run22.py")
    assert data["eval"] == sha(V / "src/evaluate.py")
    assert data["arena"] == sha(R / "src/arena/engine.py")
    assert data["partners"] == sha(Z / "partner6.py")
    assert data["design"] == sha(D / "design.json")
    assert plan["training"] == sha(D / "lab22.py")
    assert all(plan["partners"][p] == sha(D / (p + ".npz"))
               for p in ("delta", "kiwi", "bronze"))
    assert data["maps"] == plan["maps"] == layouts()
    assert len(data["rows"]) == 120 and len(data["maps"]) == 20
    rows = iter(data["rows"])
    for i, spec in enumerate(data["maps"]):
        names = ("delta", "kiwi", "bronze") if i < 10 else ("kiwi", "bronze")
        seeds = ev.seed_config(1339807 + i, spec)
        for p, side in [("self", -1)] + [(p, j) for p in names for j in (0, 1)]:
            row = next(rows)
            ref = dict(map=spec["id"], family=spec["family"], split=spec["split"],
                       policy="final", partner=p, role=side, **seeds)
            assert all(row[k] == v for k, v in ref.items())
            assert 0 <= row["max_batch_seconds"] <= row["act_seconds"] < math.inf
            assert len(row["orders"]) == N and all(
                type(x) is int and x >= 0 for x in row["orders"]
            )
            assert row["mean"] == sum(row["orders"]) / N


def select(rows):
    """Slowest global calls followed by a new self-play and a cross-play stress case."""
    selected = {}
    used_families = set()
    used_maps = set()

    def choose(label, metric, fresh=None):
        indices = [i for i, r in enumerate(rows)
                   if fresh is None or i not in selected and fresh(r)]
        if fresh is not None:
            # Prefer an untested family, then a new kitchen within that family.
            choices = [i for i in indices if rows[i]["family"] not in used_families]
            indices = choices or [i for i in indices if rows[i]["map"] not in used_maps] or indices
        i = max(indices, key=lambda k: rows[k][metric])
        used_families.add(rows[i]["family"])
        used_maps.add(rows[i]["map"])
        selected.setdefault(i, []).append((label, metric))

    choose("global_batch", "max_batch_seconds")
    choose("global_total", "act_seconds")
    choose("transfer_self", "max_batch_seconds",
           lambda r: r["family"] in TARGET and r["split"] == "new" and r["role"] == -1)
    choose("target_cross", "act_seconds",
           lambda r: r["family"] in TARGET and r["role"] != -1)
    choose("joint_ring", "act_seconds",
           lambda r: r["map"] in ("counter_circuit","known-ring") and r["role"] != -1)
    for name in ("asymm_advantages","coord_ring","known-bottleneck","known-multiroom"):
        if any(rows[i]["map"]==name and rows[i]["role"]!=-1 for i in selected):continue
        choose("new_"+name,"act_seconds",lambda r: r["map"]==name and r["role"]!=-1)
    for family in ('open','bottleneck','handoff'):
        if any(row['family']==family and row['split']=='new' and row['role']!=-1
               for j,row in enumerate(rows) if j in selected):continue
        choose('transfer_'+family,'act_seconds',lambda row:
            row['family']==family and row['split']=='new' and row['role']!=-1)
    return selected


def run(base):
    assert N == 16 and HORIZON == 400 and __debug__
    version = "base" if base else "src"
    root = R / version if base else R / 'src'
    archive = root / "oj.zip" if base else root.parent / "oj.zip"
    log = R / "logs" / (version + "-fresh.json")
    dest = R / "logs" / ("pinned-fresh-base.json" if base else "pinned-fresh.json")
    log_sha = sha(log)
    data = read(log)
    digest = freeze(root)
    if base:
        assert digest == read(D / "design.json")["base"]
    validate(data, digest)
    maps = {spec["id"]: spec for spec in data["maps"]}
    harness = load_harness()
    report = dict(version=version, archive_sha256=digest, source_sha256=log_sha,
                  script_sha256=sha(Path(__file__)), harness_sha256=sha(HARNESS),
                  python=platform.python_version(), numpy=np.__version__,
                  limits=LIMITS, rows=[])
    with TemporaryDirectory(prefix="pinned22-") as tmp:
        folder = Path(tmp).resolve()
        with ZipFile(archive) as z:
            names = z.namelist()
            assert "submission.py" in names and len(set(names)) == len(names)
            assert all(Path(n).name == n and n not in (".", "..") for n in names)
            assert not set(names).intersection({"partner6.py", "lab22.py", "delta.npz",
                                                "kiwi.npz", "bronze.npz"})
            z.extractall(folder)
        assert all(sha(folder / n) == sha(root / n) for n in names)
        for index, criteria in select(data["rows"]).items():
            row = data["rows"][index]
            keys = [metric for _, metric in criteria]
            job = (log.stem, log_sha, maps[row["map"]], row, keys)
            result = harness.replay(folder, job, HORIZON, os.environ.copy())
            assert result["orders_verified"] and result["orders"] == row["orders"]
            result.update(reasons=[label for label, _ in criteria], index=index,
                          split=row["split"], family=row["family"])
            report["rows"].append(result)
    assert digest == sha(archive) == freeze(root) and sha(log) == log_sha
    assert report["script_sha256"] == sha(Path(__file__))
    assert report["harness_sha256"] == sha(HARNESS)
    rows = report["rows"]
    report["summary"] = dict(
        episodes=len(rows) * N,
        max_wall={metric: max(r["wall"][metric] for r in rows) for metric in LIMITS},
        peak_working_set_mib=max(r["peak_working_set_mib"] for r in rows),
        alerts=sum(len(r["alerts"]) for r in rows),
    )
    save(dest, report)
    print(dest.name, report["summary"], flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", action="store_true")
    run(parser.parse_args().base)


