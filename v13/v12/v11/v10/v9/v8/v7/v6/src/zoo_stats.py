"""Compare two 120-condition local neural-partner trials from zoo_eval.py.

Run python -E -B src/zoo_stats.py after both full logs are present. The
--self-test compares the V5 archive against itself without printing scores
or writing any files. No simulator, model execution or training is needed.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from arena.common import write_json
from zoo_eval import FAMILIES, FROZEN, R, ev, freeze, plan


N = 16
SEED = 2026
REPS = 2000
PARTNERS = {"public": ("rush", "team", "hold"), "new": ("team", "hold")}
TIMES = {"init_seconds": 30, "max_batch_seconds": 5, "act_seconds": 120}
RUNTIME = {"python", "numpy", "jax", "jaxlib", "jaxmarl", "flax"}


def require(ok, reason):
    if not ok:
        raise ValueError(f"Invalid paired experiment: {reason}")


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate_snapshot(folder, hashes):
    """Also check the manifest, not only the recursive import fingerprint."""
    require((FROZEN/"neural_partner.py").read_bytes()==(R/"src/neural_partner.py").read_bytes(), "neural feature module")
    require(hashes == freeze(folder), f"working-tree mismatch for {folder.name}")
    lines = (folder / "manifest.txt").read_text(encoding="utf-8-sig").splitlines()
    files = [s.strip() for s in lines if s.strip() and not s.lstrip().startswith("#")]
    require(sorted(files) == sorted(hashes["agent"]), "submission manifest")
    archive = folder.parent / "oj.zip"
    if archive.exists():
        with ZipFile(archive) as z:
            require(sorted(z.namelist()) == sorted(files), "submission ZIP listing")
            for name in files:
                require(
                    sha256(z.read(name)).hexdigest() == hashes["agent"][name],
                    f"ZIP and tested module differ: {name}",
                )


def read(version, specs):
    source = R / "logs" / f"zoo-{version}.json"
    raw = source.read_bytes()
    data = json.loads(raw)
    require(data["version"] == version, "version tag")
    validate_snapshot(FROZEN if version == "v5" else R / "src", data["hashes"])
    require(data["maps"] == specs, "layout or map ordering")
    runtime = data["simulator"]
    require(
        runtime.keys() == RUNTIME
        and all(type(s) is str and s for s in runtime.values()),
        "incomplete simulator versions",
    )
    require(type(data["workers"]) is int and data["workers"] > 0, "workers")
    require(type(data["cached"]) is int and 0 <= data["cached"] <= len(specs), "cached")
    require(number(data["seconds"]) and data["seconds"] > 0, "wall time")
    return data, sha256(raw).hexdigest()


def index(rows, specs):
    """Require the designed cells and draws even if both logs were altered."""
    lookup = {(r["map"], r["partner"], r["role"]): r for r in rows}
    require(len(rows) == len(lookup) == 120, "duplicate or missing cell")
    ordered = []
    for idx, m in enumerate(specs):
        cfg = ev.seed_config(2001 + idx, m)
        partners = PARTNERS[m["split"]]
        cells = [("self", -1)] + [(p, i) for p in partners for i in (0, 1)]
        for partner, role in cells:
            key = (m["id"], partner, role)
            require(key in lookup, f"missing {key}")
            row = lookup[key]
            require(
                row["policy"] == "final"
                and type(row["role"]) is int
                and row["family"] == m["family"]
                and row["split"] == m["split"],
                (key, "design"),
            )
            for attr, expected in cfg.items():
                value = row[attr]
                require(
                    type(value) is type(expected) and value == expected, (key, attr)
                )
                if isinstance(value, list):
                    require(
                        len(value) == N and all(type(v) is int for v in value),
                        (key, attr, "seeds"),
                    )
            orders = row["orders"]
            require(
                len(orders) == N
                and all(type(n) is int and 0 <= n <= 800 for n in orders),
                (key, "invalid episode orders"),
            )
            expected = {
                "mean": np.mean(orders),
                "std": np.std(orders),
                "zero_rate": orders.count(0) / N,
            }
            for attr, value in expected.items():
                require(
                    number(row[attr]) and abs(row[attr] - value) < 1e-10, (key, attr)
                )
            for attr in TIMES:
                require(number(row[attr]) and row[attr] >= 0, (key, attr))
            require(
                row["max_batch_seconds"] <= row["act_seconds"] + 1e-10,
                (key, "batch exceeds cumulative time"),
            )
            ordered.append(row)
    return ordered


def cell(row):
    return {name: row[name] for name in ("map", "partner", "role")}


def timing(rows, data):
    def peak(key):
        return max(rows, key=lambda r: r[key])

    return {
        "max": {key: peak(key)[key] for key in TIMES},
        "at": {key: cell(peak(key)) for key in TIMES},
        "alerts": [
            dict(**cell(r), field=key, seconds=r[key], limit=limit)
            for r in rows
            for key, limit in TIMES.items()
            if r[key] > limit
        ],
        "sum_act_seconds": math.fsum(r["act_seconds"] for r in rows),
        "wall_seconds": data["seconds"],
        "cached_layouts": data["cached"],
        "workers": data["workers"],
    }


def counts(orders):
    old, new = orders[:, 0], orders[:, 1]
    diff = new - old
    z5, z6 = int((old == 0).sum()), int((new == 0).sum())
    signs = np.sign(diff.sum(axis=1))
    return dict(
        episodes=old.size,
        wins=int((diff > 0).sum()),
        ties=int((diff == 0).sum()),
        losses=int((diff < 0).sum()),
        zero=dict(v5=z5, v6=z6, delta=z6 - z5),
        zero_resolved=int(((old == 0) & (new > 0)).sum()),
        zero_introduced=int(((old > 0) & (new == 0)).sum()),
        conditions=len(signs),
        improved=int((signs > 0).sum()),
        unchanged=int((signs == 0).sum()),
        regressed=int((signs < 0).sum()),
    )


def compare(left, right, specs):
    require(left["simulator"] == right["simulator"], "simulator mismatch")
    for section in ("evaluation", "neural", "external"):
        require(
            left["hashes"][section] == right["hashes"][section],
            f"{section} dependency mismatch",
        )
    old, new = (index(log["rows"], specs) for log in (left, right))
    pairs = list(zip(old, new, strict=True))
    orders = np.array([[a["orders"], b["orders"]] for a, b in pairs], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    # Both versions, all roles and all partners on a map share episode indices.
    # Keep the first column unsampled for the point estimate.
    draws = {
        m["id"]: np.vstack((np.arange(N), rng.integers(N, size=(REPS, N))))
        for m in specs
    }
    means = np.stack(
        [arr[:, draws[r["map"]]].mean(axis=2) for r, arr in zip(old, orders)]
    )

    def group(ids, key):
        groups = {}
        for i in ids:
            groups.setdefault(old[i][key], []).append(i)
        return groups

    def score(ids, weights):
        total = math.fsum(weights[i] for i in ids)
        w = np.asarray([weights[i] / total for i in ids])
        s5, s6 = np.einsum("i,ijk->jk", w, means[ids])
        curves = dict(v5=s5, v6=s6, delta=s6 - s5)
        return dict(
            **{k: float(v[0]) for k, v in curves.items()},
            ci95={
                k: np.quantile(v[1:], [0.025, 0.975]).tolist()
                for k, v in curves.items()
            },
            **counts(orders[ids]),
        )

    # The unconditional B weight of each cell. Conditional means use the
    # same weights renormalized over the requested split, role or partner.
    weights = {}
    ids = list(range(len(old)))
    splits = group(ids, "split")
    for split, block in splits.items():
        families = group(block, "family")
        require(set(families) == set(FAMILIES), (split, "family coverage"))
        for family in families.values():
            maps = group(family, "map")
            for layout in maps.values():
                mass = 1.0 / (7 * len(families) * len(maps))
                self_mass, cross_mass = (2, 3) if split == "public" else (1, 1)
                weights[layout[0]] = mass * self_mass
                for i in layout[1:]:
                    weights[i] = mass * cross_mass / (len(layout) - 1)
    require(math.isclose(math.fsum(weights.values()), 1.0), "total condition weights")

    def tracks(block):
        s = [i for i in block if old[i]["partner"] == "self"]
        c = [i for i in block if old[i]["partner"] != "self"]
        result = dict(
            self=score(s, weights), cross=score(c, weights), **counts(orders[block])
        )
        result["partners"] = {}
        for partner, rows in group(c, "partner").items():
            result["partners"][partner] = dict(
                **score(rows, weights),
                roles={
                    str(k): score(v, weights) for k, v in group(rows, "role").items()
                },
            )
        result["roles"] = {
            str(k): score(v, weights) for k, v in group(c, "role").items()
        }
        if old[block[0]]["split"] == "new":
            result["transfer"] = score(block, weights)
        return result

    out = dict(b=score(ids, weights), all=counts(orders))
    for split, block in splits.items():
        out[split] = tracks(block)
        out[split]["families"] = {
            k: tracks(v) for k, v in group(block, "family").items()
        }
        out[split]["by_map"] = {k: tracks(v) for k, v in group(block, "map").items()}
    for key in ("v5", "v6", "delta"):
        p, t = out["public"], out["new"]
        expected = (
            2 * p["self"][key] + 3 * p["cross"][key] + t["self"][key] + t["cross"][key]
        ) / 7
        require(abs(out["b"][key] - expected) < 1e-10, f"weighted total {key}")
    out["timings"] = {"v5": timing(old, left), "v6": timing(new, right)}
    out["simulator"] = left["simulator"]
    out["bootstrap"] = dict(
        samples=REPS,
        seed=SEED,
        unit="within-layout paired episode",
        confidence=0.95,
        method="percentile",
    )
    out["notes"] = [
        "Local neural-teammate trials, not official scores. Delta is V6 minus V5.",
        "Average roles, partners, layouts within family, then five families equally.",
        "B = (2 public self + 3 public cross + new self + new cross) / 7.",
        "Zero counts and wins, ties, losses are unweighted paired episode counts.",
        "Improved, unchanged and regressed refer to condition means.",
        "Roles denote the controlled side. Partner and role tables exclude self-play.",
        "Intervals condition on fixed maps and partners. The same episode draws apply "
        "to all conditions on one map and to both versions.",
        "Timing covers policy calls only. Parallel test wall time does not certify OJ runtime.",
    ]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    specs = plan()
    require(len(specs) == len({m["id"] for m in specs}) == 20, "layout count")
    require(Counter(m["split"] for m in specs) == {"public": 10, "new": 10}, "splits")
    old, h5 = read("v5", specs)
    new, h6 = (old, h5) if args.self_test else read("v6", specs)
    out = compare(old, new, specs)
    if args.self_test:
        require(
            out["b"]["ties"] == 1920 and out["b"]["ci95"]["delta"] == [0, 0],
            "nonzero identity differences",
        )
        print(
            "PASS: V5/V5, 120 matched cells, 1920 tied pairs, null bootstrap interval."
        )
        return
    out["source_sha256"] = {"v5": h5, "v6": h6, "zoo_stats.py": ev.sha(Path(__file__))}
    out["policy_sha256"] = {"v5": old["hashes"]["agent"], "v6": new["hashes"]["agent"]}
    out["external_sha256"] = old["hashes"]["external"]
    write_json(R / "logs/zoo-comparison.json", out)
    for label, score in [
        ("public self", out["public"]["self"]),
        ("public cross", out["public"]["cross"]),
        ("new transfer", out["new"]["transfer"]),
        ("B", out["b"]),
    ]:
        print(
            label,
            f"{score['v5']:.6f} -> {score['v6']:.6f} ({score['delta']:+.6f})",
            "paired 95% CI",
            score["ci95"]["delta"],
        )
    print("All pairs", out["all"])
    for v, times in out["timings"].items():
        print(v, "max seconds", times["max"], "alerts", len(times["alerts"]))


if __name__ == "__main__":
    main()
