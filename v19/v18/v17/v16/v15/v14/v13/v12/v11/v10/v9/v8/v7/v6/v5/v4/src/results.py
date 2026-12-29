"""Validate the per-condition measurements and compute hierarchical scores.

python src/results.py --suite final
python src/results.py --suite extra fresh
If v3 logs are available, --baseline points to their directory.
"""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from benchmark import LOG, ROOT, ev, maps, trials, read_json, write_json
from arena.maps import FAMILIES

REPS, SEED = 1000, 2026
BASELINE = ROOT / "reference" / "logs"


def key(row):
    return row["map"], row["partner"], row["role"]


def validate(data):
    """Reject missing or repeated cells, changed layout/seed lists and bad summaries."""
    suite, n = data["suite"], data["episodes"]
    specs = maps(suite, data.get("subset", "all"))
    if (
        n < 2
        or n > 16
        or n % 2
        or (suite != "quick" and n != 16)
        or data["horizon"] != 400
    ):
        raise ValueError("Incorrect horizon or batch size")
    if data["maps"] != [spec for _, spec in specs]:
        raise ValueError("Map grid, generators or split changed")
    cells = {key(r): r for r in data["rows"]}
    if len(cells) != len(data["rows"]) or len(cells) != len(specs) * len(trials(suite)):
        raise ValueError("Duplicate or incomplete conditions")
    old = ev.N
    try:
        ev.N = n
        for i, m in specs:
            expected = ev.seed_config(i, m)
            for p, role in trials(suite):
                label = (m["id"], p, role)
                row = cells[label]
                for field, value in dict(
                    **expected, policy="final", split=m["split"], family=m["family"]
                ).items():
                    if row[field] != value:
                        raise ValueError((label, field, "mismatch"))
                orders = row["orders"]
                if len(orders) != n or any(
                    type(o) is not int or not 0 <= o <= 800 for o in orders
                ):
                    raise ValueError((label, "orders"))
                values = np.asarray(orders)
                summary = (values.mean(), values.std(), np.mean(values == 0))
                if not np.allclose(
                    [row[f] for f in ("mean", "std", "zero_rate")],
                    summary,
                    atol=1e-11,
                    rtol=0,
                ):
                    raise ValueError((label, "inconsistent statistics"))
                for fld in ("act_seconds", "max_batch_seconds", "init_seconds"):
                    value = row.get(fld, 0.0)
                    if not np.isfinite(value) or value < 0:
                        raise ValueError((label, fld))
    finally:
        ev.N = old
    return cells


def baseline(data, path):
    """Align by map, partner, role and episode, including prefixes for quick tests."""
    suite = data["suite"]
    filename = path / ("final.json" if suite == "quick" else f"{suite}.json")
    if not filename.is_file():
        return None
    base = read_json(filename)
    old_maps = {m["id"]: m for m in base["maps"]}
    for m in data["maps"]:
        expected = dict(old_maps[m["id"]], split=m["split"])
        if expected != m:
            raise ValueError("Baseline grid differs: " + m["id"])
    old = {key(r): r for r in base["rows"] if r["policy"] == "final"}
    rows = []
    n = data["episodes"]
    for row in data["rows"]:
        src = old[key(row)]
        for f in ("env_seeds", "seeds0", "seeds1"):
            if row[f] != src[f][:n]:
                raise ValueError(f"Unpaired baseline: {f}")
        if any(
            row[f] != src[f] for f in ("random_spawn", "swap_starts", "family", "split")
        ):
            raise ValueError("Baseline experiment differs")
        x = np.asarray(src["orders"][:n])
        rows.append(
            dict(
                src,
                orders=x.tolist(),
                mean=float(x.mean()),
                std=float(x.std()),
                zero_rate=float((x == 0).mean()),
                **{f: src[f][:n] for f in ("env_seeds", "seeds0", "seeds1")},
            )
        )
    paired = dict(data, rows=rows)
    validate(paired)
    return paired


def bootstrap(x, rng):
    idx = rng.integers(0, x.shape[1], (REPS, x.shape[1]))
    return np.column_stack((x.mean(axis=1), x[:, idx].mean(axis=2)))


def aggregate(data, cells):
    """Matrix columns are point estimate and paired bootstrap replicates.

    Equal weight for the five families, then for each map in a family.
    Within each map, pair role 0 and 1 before averaging teammate styles.
    """
    rng = np.random.default_rng(SEED)
    styles = [p for p, r in trials(data["suite"]) if r == 0]
    maps_by_id = {}
    # Match the original balanced bootstrap draw order (split, then family) so
    # the v3 point and interval can also be recovered byte-for-byte numerically.
    grouped = {}
    for m in data["maps"]:
        grouped.setdefault((m["split"], m["family"]), []).append(m)
    for m in [m for group in grouped.values() for m in group]:
        name = m["id"]
        rows = [cells[name, p, r] for p, r in trials(data["suite"])]
        raw = np.asarray([r["orders"] for r in rows])
        sample = bootstrap(raw, rng)
        self = sample[0]
        cross = sample[1:].reshape(len(styles), 2, -1).mean(axis=1).mean(axis=0)
        sd = np.array([r["std"] for r in rows])
        zero = (raw == 0).mean(axis=1)
        stat = dict(self=self, cross=cross)
        for i, s in enumerate(styles):
            for role in (0, 1):
                stat[f"{s}_{role}"] = sample[1 + 2 * i + role]
        for field, vals in (("std", sd), ("zero", zero)):
            stat[f"self_{field}"] = np.array([vals[0]])
            stat[f"cross_{field}"] = np.array([vals[1:].mean()])
        maps_by_id[name] = stat

    def average(block):
        return {name: np.mean([r[name] for r in block], axis=0) for name in block[0]}

    splits = {}
    breakdown = {}
    for split in dict.fromkeys(m["split"] for m in data["maps"]):
        parts = {}
        for f in FAMILIES:
            parts[f] = average(
                [
                    maps_by_id[m["id"]]
                    for m in data["maps"]
                    if m["split"] == split and m["family"] == f
                ]
            )
        splits[split] = average(list(parts.values()))
        breakdown[split] = parts
    reports = {}
    for split, record in splits.items():
        reports[f"{split}_self"] = record["self"]
        reports[f"{split}_cross"] = record["cross"]
        if split != "public":
            reports[f"{split}_transfer"] = (record["self"] + record["cross"]) / 2
    if "public" in splits and "new" in splits:
        reports["b"] = (
            2 * reports["public_self"]
            + 3 * reports["public_cross"]
            + 2 * reports["new_transfer"]
        ) / 7
    return dict(scores=reports, splits=splits, families=breakdown, maps=maps_by_id)


def point(tree):
    return {
        k: point(v) if isinstance(v, dict) else float(v[0]) for k, v in tree.items()
    }


def subtract(a, b):
    return {
        k: subtract(v, b[k]) if isinstance(v, dict) else v - b[k] for k, v in a.items()
    }


def confidence(arrays):
    return {k: np.quantile(v[1:], [0.025, 0.975]).tolist() for k, v in arrays.items()}


def summarize(data, base=None):
    cells = validate(data)
    values = aggregate(data, cells)
    result = point(values)
    rows = data["rows"]
    weakest = min(rows, key=lambda r: r["mean"])
    result.update(
        episodes=sum(len(r["orders"]) for r in rows),
        conditions=len(rows),
        total_orders=sum(sum(r["orders"]) for r in rows),
        zero_count=sum(r["orders"].count(0) for r in rows),
        ci95=confidence(values["scores"]),
        bootstrap={"samples": REPS, "seed": SEED},
        weakest=weakest,
        timings={
            k: max(r.get(k, 0.0) for r in rows)
            for k in ("init_seconds", "max_batch_seconds", "act_seconds")
        },
        timing_alerts=[
            key(r)
            for r in rows
            if r.get("init_seconds", 0) > 30
            or r["max_batch_seconds"] > 5
            or r["act_seconds"] > 120
        ],
    )
    if base is not None:
        old = validate(base)
        old_values = aggregate(base, old)
        result["v3"] = point(old_values)
        delta = subtract(values, old_values)
        result["delta"] = point(delta)
        result["delta_ci95"] = confidence(delta["scores"])
        result["condition_deltas"] = [
            dict(
                map=k[0],
                partner=k[1],
                role=k[2],
                v3=old[k]["mean"],
                v4=r["mean"],
                delta=r["mean"] - old[k]["mean"],
            )
            for k, r in cells.items()
        ]
        result["verdict"] = dict(
            Counter(
                "improved"
                if d["delta"] > 0
                else "regressed"
                if d["delta"] < 0
                else "same"
                for d in result["condition_deltas"]
            )
        )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--suite",
        nargs="+",
        default=["final"],
        choices=[
            "final",
            "fresh",
            "extra",
            "quick",
            "quick-public",
            "quick-new",
            "final-public",
            "final-new",
        ],
    )
    ap.add_argument("--baseline", type=Path, default=BASELINE)
    args = ap.parse_args()
    for name in args.suite:
        data = read_json(LOG / f"{name}.json")
        stats = summarize(data, baseline(data, args.baseline))
        stats["sha256"] = data["sha256"]
        stats["source_log_sha256"] = ev.sha(LOG / f"{name}.json")
        write_json(LOG / f"results-{name}.json", stats)
        print(name, "scores", stats["scores"], "95% intervals", stats["ci95"])
        if "delta" in stats:
            print("change vs v3", stats["delta"]["scores"], stats["verdict"])
        print(
            "zero orders",
            stats["zero_count"],
            "/",
            stats["episodes"],
            "timing maxima",
            stats["timings"],
        )
        if stats["timing_alerts"]:
            print("timing alerts", stats["timing_alerts"])


if __name__ == "__main__":
    main()

