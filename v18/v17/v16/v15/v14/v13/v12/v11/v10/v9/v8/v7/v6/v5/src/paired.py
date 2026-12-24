"""Recompute paired results from five complete JAX suites. Run python -B src/paired.py."""

from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import fmean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs"
N = 16
FAMILIES = ("open", "ring", "bottleneck", "handoff", "multiroom")
SUITES = {
    "final": ({"public": 10, "new": 10}, ("balanced", "delivery", "patient")),
    "fresh": ({"fresh": 10}, ("balanced", "delivery", "patient")),
    "extra": ({"extra": 30}, ("balanced",)),
    "strangers-jax": ({"public": 10}, ("v1", "noisy_cook")),
    "heldout": ({"public": 10}, ("neural",)),
}


def check(ok, context):
    if not ok:
        raise ValueError(context)


def paired(suite, old, new, public):
    """Require a full rectangular design on identical layouts and random streams."""
    splits, partners = SUITES[suite]
    check(old["horizon"] == new["horizon"] == 400, "horizon")
    fields = ["family", "random_spawn", "swap_starts", "env_seeds"]
    cases = [(p, r) for p in partners for r in (0, 1)]
    if suite == "strangers-jax":
        check(old["engine"] == new["engine"] == "jax", "engine")
        for key in (
            "public-maps.json",
            "base/src/model.npz",
            "base/src/submission.py",
            "src/strangers.py",
            "src/arena/engine.py",
            "src/arena/maps.py",
        ):
            check(old["sha256"][key] == new["sha256"][key], key)
        for key in ("noise_probability", "swapped_indices"):
            check(old[key] == new[key], key)
        fields += ["actor_seeds", "partner_seeds", "initial_poses"]
        specs = public
    else:
        check(old["simulator"] == new["simulator"], "simulator")
        fields += ["seeds0", "seeds1", "split"]
        specs = {m["id"]: m for m in old["maps"]}
        check(len(specs) == len(old["maps"]) == len(new["maps"]), "duplicate maps")
        check(specs == {m["id"]: m for m in new["maps"]}, "map grid or split")
        if "public" in splits:
            check(
                {k: m for k, m in specs.items() if m["split"] == "public"} == public,
                "public layouts",
            )
        if suite == "heldout":
            check(old["partner"] == new["partner"], "neural teammate")
            for key in ("neural", "evaluation"):
                check(old["sha256"][key] == new["sha256"][key], key)
            fields.append("partner_role")
        else:
            check(old["suite"] == new["suite"] == suite, "suite")
            check(old["benchmark_sha256"] == new["benchmark_sha256"], "evaluator")
            cases.append(("self", -1))
    check(Counter(m["split"] for m in specs.values()) == splits, "split sizes")
    expected = {(m, p, r) for m in specs for p, r in cases}

    def index(data):
        rows = {(r["map"], r["partner"], r["role"]): r for r in data["rows"]}
        check(
            len(rows) == len(data["rows"]) and set(rows) == expected,
            (suite, "missing or duplicate condition"),
        )
        return rows

    before, after = index(old), index(new)
    pairs = []
    for key in sorted(expected):
        left, right = before[key], after[key]
        name, partner, role = key
        spec = specs[name]
        for field in fields:
            check(left[field] == right[field], (suite, key, field))
            if field.endswith("seeds") or field in (
                "seeds0",
                "seeds1",
                "initial_poses",
            ):
                check(len(left[field]) == N, (suite, key, field, "batch size"))
        check(
            left["family"] == spec["family"]
            and left.get("split", "public") == spec["split"],
            (key, "layout metadata"),
        )
        if suite == "heldout":
            check(left["partner_role"] == 1 - role, (key, "partner role"))
        for row in (left, right):
            values = row["orders"]
            check(
                len(values) == N
                and all(type(x) is int and 0 <= x <= 800 for x in values)
                and isclose(fmean(values), row["mean"], abs_tol=1e-10),
                (key, "orders"),
            )
        pairs.append(
            (
                spec["split"],
                spec["family"],
                name,
                partner,
                role,
                left["orders"],
                right["orders"],
            )
        )
    return pairs


def group(rows, pos):
    result = {}
    for row in rows:
        result.setdefault(row[pos], []).append(row)
    return result


def score(old, new):
    return {"v3": old, "current": new, "delta": new - old}


def counts(rows):
    """Raw paired comparisons count each episode once, independent of score weights."""
    pairs = [(a, b) for row in rows for a, b in zip(row[5], row[6])]
    wins = sum(b > a for a, b in pairs)
    losses = sum(b < a for a, b in pairs)
    return dict(
        episodes=len(pairs),
        wins=wins,
        ties=len(pairs) - wins - losses,
        losses=losses,
        zero=score(sum(a == 0 for a, b in pairs), sum(b == 0 for a, b in pairs)),
        zero_resolved=sum(a == 0 < b for a, b in pairs),
        zero_introduced=sum(b == 0 < a for a, b in pairs),
    )


def metric(rows):
    def mean(block, col, depth=1):
        if depth == 5:
            return fmean(block[0][col])
        return fmean(mean(g, col, depth + 1) for g in group(block, depth).values())

    return dict(**score(mean(rows, 5), mean(rows, 6)), **counts(rows))


def tracks(rows, transfer):
    solo = [r for r in rows if r[3] == "self"]
    cross = [r for r in rows if r[3] != "self"]
    out = {"cross": metric(cross)}
    if solo:
        out["self"] = metric(solo)
        if transfer:
            out["transfer"] = score(
                *[(out["self"][v] + out["cross"][v]) / 2 for v in ("v3", "current")]
            )
    return out


def difference_intervals(rows, transfer):
    """Resample episodes jointly within map across versions, roles and teammates."""
    rng = np.random.default_rng(2026)
    family_means = []
    for _, family in sorted(group(rows, 1).items()):
        means = []
        for _, block in sorted(group(family, 2).items()):
            indices = rng.integers(N, size=(1000, N))
            # Validation ensures a full, equally replicated partner-role grid.
            cross = [r for r in block if r[3] != "self"]
            solo = [r for r in block if r[3] == "self"]
            values = []
            for cells in (cross, solo):
                if cells:
                    delta = np.mean([np.subtract(r[6], r[5]) for r in cells], axis=0)
                    values.append(delta[indices].mean(axis=1))
            means.append(values)
        family_means.append(np.mean(means, axis=0))
    draws = np.mean(family_means, axis=0)
    by_track = dict(zip(("cross", "self"), draws))
    if transfer:
        by_track["transfer"] = draws.mean(axis=0)
    return {k: np.quantile(v, (0.025, 0.975)).tolist() for k, v in by_track.items()}


def breakdown(rows, transfer):
    families = group(rows, 1)
    check(set(families) == set(FAMILIES), "family coverage")
    cross = [r for r in rows if r[3] != "self"]
    return dict(
        maps=len(group(rows, 2)),
        **counts(rows),
        **tracks(rows, transfer),
        delta_ci95=difference_intervals(rows, transfer),
        families={f: tracks(g, transfer) for f, g in families.items()},
        roles={r: metric(g) for r, g in group(cross, 4).items()},
        partners={
            p: dict(**metric(g), roles={r: metric(h) for r, h in group(g, 4).items()})
            for p, g in group(cross, 3).items()
        },
    )


def compare(suites, public):
    result = {}
    unseen, all_rows, grids = [], [], set()
    for suite, (old, new) in suites.items():
        for i, run in enumerate((old, new)):
            expected = suites["final"][i]["sha256"]
            actual = run["sha256"]
            if suite == "heldout":
                actual = {"src/" + p: val for p, val in actual["agent"].items()}
            check(
                all(actual.get(p) == val for p, val in expected.items()),
                (suite, "inconsistent policy snapshot"),
            )
        rows = paired(suite, old, new, public)
        all_rows.extend(rows)
        subsets = group(rows, 0)
        result[suite] = {s: breakdown(g, s != "public") for s, g in subsets.items()}
        if suite == "final":
            pub, gen = result[suite]["public"], result[suite]["new"]
            result[suite]["b"] = score(
                *[
                    (2 * pub["self"][v] + 3 * pub["cross"][v] + 2 * gen["transfer"][v])
                    / 7
                    for v in ("v3", "current")
                ]
            )
        unseen.extend(
            r for r in rows if r[0] != "public" and r[3] in ("self", "balanced")
        )
        grids.update(
            tuple(m["grid"]) for m in new.get("maps", []) if m["split"] != "public"
        )
    check(
        len(group(unseen, 2)) == len(grids) == 50
        and all(len(group(g, 2)) == 10 for g in group(unseen, 1).values()),
        "new map coverage",
    )
    result["balanced50"] = breakdown(unseen, True)
    result["all_unique_trials"] = counts(all_rows)
    return result


def main():
    hashes = {}

    def read(path):
        raw = path.read_bytes()
        hashes[path.relative_to(ROOT).as_posix()] = sha256(raw).hexdigest()
        return json.loads(raw)

    public = {
        m["id"]: dict(m, split="public", generator_seed=None)
        for m in read(ROOT / "public-maps.json")
    }
    suites = {}
    for name in SUITES:
        if name == "heldout":
            files = LOG / "heldout-v3.json", LOG / "heldout-current.json"
        else:
            files = (
                ROOT / "reference" / "logs" / (name + ".json"),
                LOG / (name + ".json"),
            )
        suites[name] = tuple(map(read, files))
    check(
        suites["strangers-jax"][1]["sha256"]["public-maps.json"]
        == hashes["public-maps.json"],
        "public map file changed",
    )
    report = compare(suites, public)
    report["source_sha256"] = hashes
    report["notes"] = [
        "current minus v3. Scores average roles, then partners, maps and families equally.",
        "Transfer weights self and cross equally. Raw counts are unweighted.",
        "balanced50 reuses new maps from final, fresh and extra. It adds no trials.",
        "Only final uses B. All measurements are local.",
        "delta_ci95 uses 1000 paired bootstrap draws, seed 2026, conditional on fixed layouts and teammates.",
    ]
    (LOG / "paired.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print("final", report["final"]["b"])
    for name in ("fresh", "extra"):
        print(name, report[name][name]["transfer"])
    for name in ("strangers-jax", "heldout"):
        print(name, report[name]["public"]["cross"])
    for track in ("self", "cross", "transfer"):
        print("balanced50", track, report["balanced50"][track])
    print("all", report["all_unique_trials"])


if __name__ == "__main__":
    main()
