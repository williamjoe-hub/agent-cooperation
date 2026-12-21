"""Check frozen-policy provenance and summarize condition-level latency.

python -B src/latency5.py              # requires all V5 benchmark results
python -B src/latency5.py --self-test  # validate archived V4, write nothing
"""

import argparse
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
from statistics import median
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
LIMITS = {"init_seconds": 30, "max_batch_seconds": 5, "act_seconds": 120}
COLD_KEYS = dict(zip(LIMITS, ("load", "batch", "condition")))
TOTAL_LIMIT = 1800
CLASSIC = ("self", "balanced", "delivery", "patient")
MIX = ("self", "balanced", "neural")
DESIGN = {
    "final": (20, CLASSIC),
    "fresh": (10, CLASSIC),
    "extra": (30, ("self", "balanced")),
    "heldout-current": (10, ("neural",)),
    "blind": (10, MIX),
    "independent": (10, MIX),
}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows_for(name, run, snapshot, src):
    """Use the candidate only. Archived comparator rows are never combined."""
    if name == "independent":
        check(run["agents"]["v5"] == snapshot, "independent agent")
        check(run["script_sha256"] == digest(src / "independent.py"), "independent.py")
        rows = run["versions"]["v5"]["rows"]
    elif name == "blind":
        check(run["sha256"]["current"] == snapshot, "blind agent")
        check(run["script"] == digest(src / "blind.py"), "blind.py")
        rows = run["versions"]["current"]["rows"]
    elif name == "heldout-current":
        check(run["version"] == "current" and run["horizon"] == 400, name)
        rows = run["rows"]
    else:
        expected = {"src/" + k: v for k, v in snapshot["agent"].items()}
        check(run["sha256"] == expected, f"{name} agent")
        for path, h in run["benchmark_sha256"].items():
            check(digest(src / path) == h, f"{name} evaluator {path}")
        check(run["suite"] == name and run["subset"] == "all", name)
        check(run["episodes"] == 16 and run["horizon"] == 400, name)
        rows = run["rows"]

    n, partners = DESIGN[name]
    layouts = {m["id"]: m for m in run["maps"]}
    check(len(layouts) == len(run["maps"]) == n, f"{name} maps")
    expected = {
        (m, partner, role)
        for m in layouts
        for partner in partners
        for role in ((-1,) if partner == "self" else (0, 1))
    }
    actual = {(r["map"], r["partner"], r["role"]) for r in rows}
    check(expected == actual and len(rows) == len(expected), f"{name} cells")
    for r in rows:
        check(r["policy"] == "final" and len(r["orders"]) == 16, f"{name} row")
        check(r["family"] == layouts[r["map"]]["family"], f"{name} family")
    return [dict(r, source=name) for r in rows]


def percentile95(values):
    ordered = sorted(values)
    q = (len(values) - 1) * 0.95
    index = int(q)
    return ordered[index] + (q - index) * (
        ordered[min(index + 1, len(values) - 1)] - ordered[index]
    )


def describe(row):
    return {k: row[k] for k in ("source", "map", "family", "partner", "role")}


def summarize(rows):
    result = {
        "conditions": len(rows),
        "episodes": len(rows) * 16,
        "maps": len({r["map"] for r in rows}),
        "metrics": {},
        "alerts": [],
    }
    for r in rows:
        for key in LIMITS:
            check(
                type(r[key]) in (int, float) and isfinite(r[key]) and r[key] >= 0,
                (key, describe(r)),
            )
        check(r["max_batch_seconds"] <= r["act_seconds"], describe(r))
    for key, limit in LIMITS.items():
        values = [r[key] for r in rows]
        worst = max(rows, key=lambda r: r[key])
        alerts = [
            dict(describe(r), metric=key, seconds=r[key], limit=limit)
            for r in rows
            if r[key] > limit
        ]
        result["metrics"][key] = {
            "p50": median(values),
            "p95": percentile95(values),
            "max": worst[key],
            "slowest": describe(worst),
            "over_limit": len(alerts),
        }
        result["alerts"].extend(alerts)
    result["sum_act_seconds"] = fsum(r["act_seconds"] for r in rows)
    result["sum_recorded_init_seconds"] = fsum(r["init_seconds"] for r in rows)
    return result


def report(root, testing):
    logs, src = root / "logs", root / "src"
    sources = {}

    def load(name):
        path = logs / (name + ".json")
        raw = path.read_bytes()
        sources[path.name] = sha256(raw).hexdigest()
        return json.loads(raw)

    manifest = (src / "manifest.txt").read_text(encoding="utf-8-sig").splitlines()
    names = [
        s.strip() for s in manifest if s.strip() and not s.lstrip().startswith("#")
    ]
    files = {s: digest(src / s) for s in names}
    check(len(files) == len(names) and "submission.py" in files, "source manifest")
    saved = dict(
        line.split()
        for line in (logs / "manifest.txt").read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    )
    archive = saved.pop("oj.zip")
    check(saved == files, "freeze file digests")
    verification = load("verify")
    check(
        verification["archive_sha256"] == archive
        and verification["files_sha256"] == files,
        "verification snapshot",
    )
    if (root / "oj.zip").exists():
        check(archive == digest(root / "oj.zip"), "ZIP digest")
        with ZipFile(root / "oj.zip") as z:
            check(sorted(z.namelist()) == sorted(files), "ZIP entries")
            check(
                all(sha256(z.read(k)).hexdigest() == v for k, v in files.items()),
                "ZIP files",
            )

    runs = {name: load(name) for name in DESIGN if not testing or name != "independent"}
    snapshot = runs["heldout-current"]["sha256"]
    check(files == snapshot["agent"], "heldout policy")
    for k, v in snapshot["evaluation"].items():
        check(digest(src / k) == v, f"heldout evaluator {k}")
    for k, v in snapshot["neural"].items():
        check(digest(root / k) == v, f"heldout partner {k}")
    rows = {k: rows_for(k, v, snapshot, src) for k, v in runs.items()}
    public = [
        r
        for r in rows["final"]
        if r["split"] == "public" and r["partner"] in ("self", "balanced", "delivery")
    ]
    names = {r["map"] for r in public}
    check(
        len(public) == 50 and names == {r["map"] for r in rows["heldout-current"]},
        "public rows",
    )
    grids = {
        m["id"]: m["grid"] for m in runs["final"]["maps"] if m["split"] == "public"
    }
    check(
        grids == {m["id"]: m["grid"] for m in runs["heldout-current"]["maps"]},
        "public layouts",
    )
    check(names.isdisjoint(r["map"] for r in rows["blind"]), "blind maps")
    rows["mixed120"] = public + rows["heldout-current"] + rows["blind"]
    check(len(rows["mixed120"]) == 120, "mixed120 cells")
    sections = {label: summarize(rs) for label, rs in rows.items()}
    mix = sections["mixed120"]
    mix["local_act_sum_above_1800s"] = mix["sum_act_seconds"] > TOTAL_LIMIT
    mix["by_source_act_seconds"] = {
        label: fsum(r["act_seconds"] for r in rs)
        for label, rs in (
            ("final_public_subset", public),
            ("heldout-current", rows["heldout-current"]),
            ("blind", rows["blind"]),
        )
    }

    cold = load("cold")
    check(cold["archive_sha256"] == archive, "cold ZIP digest")
    check(cold["script_sha256"] == digest(src / "cold.py"), "cold script")
    check(
        cold["horizon"] == 400 and cold["batch_size"] == 16 and len(cold["rows"]) == 6,
        "cold design",
    )
    check(
        {key: cold["limits"][v] for key, v in COLD_KEYS.items()} == LIMITS,
        "cold limits",
    )
    clocks = {}
    for clock in ("wall", "cpu"):
        measurements = [
            dict(
                source="cold",
                map=r["spec"]["id"],
                family=r["spec"]["family"],
                partner=cold["partner"],
                role=r["role"],
                **{k: r[clock][v] for k, v in COLD_KEYS.items()},
            )
            for r in cold["rows"]
        ]
        clocks[clock] = summarize(measurements)
        for k, v in COLD_KEYS.items():
            check(
                clocks[clock]["metrics"][k]["max"] == cold["maxima"][clock][v],
                f"cold {clock} {v}",
            )
    return {
        "archive_sha256": archive,
        "policy_sha256": files,
        "logs_sha256": sources,
        "limits_seconds": LIMITS,
        "suites": sections,
        "cold": clocks,
        "notes": [
            "Seconds, with linear quantiles over conditions. max_batch_seconds is each condition's maximum call time, not the distribution of all calls.",
            "All ordinary suites use elapsed wall time. Cold starts include import and initialization. CPU times are reported separately.",
            "Self-play uses role -1. For self-play the logs sum act calls from both controlled roles and record the larger initialization time.",
            "mixed120 reuses 50 public main cells, 20 public neural cells and 50 blind cells. No other suite contributes.",
            "The 1800-second flag compares a sum of timed policy calls to the course end-to-end limit for local reference only. It excludes simulator, other teammates, startup and scheduling. These measurements cannot certify OJ runtime.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    data = report(ROOT / "v4" if args.self_test else ROOT, args.self_test)
    for group in ("suites", "cold"):
        for label, info in data[group].items():
            print(
                label,
                info["conditions"],
                "max",
                [round(m["max"], 4) for m in info["metrics"].values()],
                "sum_act",
                round(info["sum_act_seconds"], 3),
                "alerts",
                len(info["alerts"]),
            )
    if not args.self_test:
        (ROOT / "logs" / "latency5.json").write_text(
            json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
