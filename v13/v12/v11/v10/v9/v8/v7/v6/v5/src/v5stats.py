"""V4/V5 local paired comparison. Run python -B src/v5stats.py.

The five original suites use the same paired.py validation and weights as V4.
The supplemental experiment reuses 70 public cells and contributes 50 new
cells, so there are 410 distinct cells, each with 16 paired episodes.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import numpy as np

import paired as p

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "v4"
VERSIONS = ("v4", "current")
NAMES = {"heldout": "heldout-current"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def relabel(data):
    """Replace the historical version label used internally by paired.py."""
    if isinstance(data, dict):
        return {"v4" if k == "v3" else k: relabel(v) for k, v in data.items()}
    return data


def load(root):
    hashes = {}

    def read(name):
        raw = (root / name).read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        return json.loads(raw)

    runs = {
        suite: read(f"logs/{NAMES.get(suite, suite)}.json")
        for suite in (*p.SUITES, "blind")
    }
    public = {
        m["id"]: dict(m, split="public", generator_seed=None)
        for m in read("public-maps.json")
    }
    manifest = (root / "src/manifest.txt").read_text(encoding="utf-8-sig")
    files = [
        f"src/{line.strip()}"
        for line in manifest.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    policy = {f: digest(root / f) for f in files}
    p.check(len(files) == len(policy) and "src/submission.py" in policy, "manifest")
    for suite in ("final", "fresh", "extra"):
        r = runs[suite]
        p.check(r["sha256"] == policy, (root, suite, "policy snapshot"))
        p.check(r["episodes"] == p.N and r["subset"] == "all", suite)
        for name, value in r["benchmark_sha256"].items():
            p.check(value == digest(root / "src" / name), (root, suite, name))
    other = runs["strangers-jax"]["sha256"]
    for name, value in other.items():
        p.check(value == digest(root / name), (root, "strangers", name))
    p.check(other["public-maps.json"] == hashes["public-maps.json"], "public maps")
    neural = runs["heldout"]["sha256"]
    p.check(
        {f"src/{k}": v for k, v in neural["agent"].items()} == policy,
        (root, "neural policy"),
    )
    for name, value in neural["evaluation"].items():
        p.check(value == digest(root / "src" / name), (root, "evaluation", name))
    for name in (
        "src/neural_partner.py",
        "logs/neural_partner.npz",
        "public-maps.json",
    ):
        p.check(neural["neural"][name] == digest(root / name), (root, "partner", name))
    blind = runs["blind"]
    p.check(blind["sha256"]["current"] == neural, (root, "blind snapshot"))
    p.check(blind["script"] == digest(root / "src/blind.py"), (root, "blind script"))
    return runs, public, hashes


def blind_pairs(left, right):
    """Validate the native supplemental log, whose policy is versions.current."""
    specs = {m["id"]: m for m in left["maps"]}
    p.check(
        len(specs) == len(left["maps"]) == len(right["maps"]) == 10
        and specs == {m["id"]: m for m in right["maps"]},
        "blind layouts",
    )
    p.check(
        Counter(m["family"] for m in left["maps"]) == {f: 2 for f in p.FAMILIES},
        "blind family sizes",
    )
    cases = [("self", -1)] + [(k, i) for k in ("balanced", "neural") for i in (0, 1)]
    expected = {(m, k, i) for m in specs for k, i in cases}

    def index(d):
        rows = d["versions"]["current"]["rows"]
        idx = {(r["map"], r["partner"], r["role"]): r for r in rows}
        p.check(len(rows) == len(idx) and idx.keys() == expected, "blind design")
        return idx

    a, b = index(left), index(right)
    result = []
    for key in sorted(expected):
        m, partner, role = key
        x, y = a[key], b[key]
        for attr in ("env_seeds", "seeds0", "seeds1", "random_spawn", "swap_starts"):
            p.check(x[attr] == y[attr], (key, attr))
            if attr not in ("random_spawn", "swap_starts"):
                p.check(len(x[attr]) == p.N and len(set(x[attr])) == p.N, (key, attr))
        for row in (x, y):
            p.check(
                row["family"] == specs[m]["family"]
                and row["split"] == specs[m]["split"] == "blind",
                key,
            )
            p.check(
                len(row["orders"]) == p.N
                and all(type(v) is int and 0 <= v <= 800 for v in row["orders"])
                and isclose(sum(row["orders"]) / p.N, row["mean"], abs_tol=1e-10),
                (key, "orders"),
            )
        result.append(
            ("blind", specs[m]["family"], m, partner, role, x["orders"], y["orders"])
        )
    return result


def summary(rows, transfer):
    out = p.breakdown(rows, transfer)
    out["by_map"] = {
        name: p.tracks(g, transfer) for name, g in p.group(rows, 2).items()
    }
    return out


def weighted(public, transfer):
    return p.score(
        *[
            (
                2 * public["self"][v]
                + 3 * public["cross"][v]
                + 2 * transfer["transfer"][v]
            )
            / 7
            for v in ("v3", "current")
        ]
    )


def draws(rows, w_self, w_cross, rng):
    """Joint episode draws for the two versions within each layout and seed block.

    The public neural cells are evaluated on separate seeds, so their index
    draws are independent of the public self and public rule-based cells.
    """
    means = []
    for _, fam in sorted(p.group(rows, 1).items()):
        values = []
        for _, block in sorted(p.group(fam, 2).items()):
            indices = rng.integers(p.N, size=(1000, p.N))
            separate = rng.integers(p.N, size=(1000, p.N))
            terms = []
            for r in block:
                idx = separate if r[0] == "public" and r[3] == "neural" else indices
                delta = np.subtract(r[6], r[5])[idx].mean(axis=1)
                weight = w_self if r[3] == "self" else w_cross / (len(block) - 1)
                terms.append(weight * delta)
            values.append(np.sum(terms, axis=0))
        means.append(np.mean(values, axis=0))
    return np.mean(means, axis=0)


def interval(pub, gen):
    rng = np.random.default_rng(2026)
    return np.quantile(
        (draws(pub, 2, 3, rng) + draws(gen, 1, 1, rng)) / 7, (0.025, 0.975)
    ).tolist()


def compare(a, b, public):
    out = {}
    all_rows, balanced = [], []
    grids, new_grids = set(), set()
    for name in p.SUITES:
        expected = [(a, a[name]), (b, b[name])]
        for root, run in expected:
            snap = run["sha256"]
            if name == "heldout":
                snap = {"src/" + f: value for f, value in snap["agent"].items()}
            p.check(
                all(snap.get(f) == h for f, h in root["final"]["sha256"].items()),
                (name, "policy mismatch"),
            )
        pairs = p.paired(name, a[name], b[name], public)
        all_rows.extend(pairs)
        groups = p.group(pairs, 0)
        out[name] = {key: summary(g, key != "public") for key, g in groups.items()}
        if name == "final":
            out[name]["b"] = weighted(out[name]["public"], out[name]["new"])
            out[name]["delta_b_ci95"] = interval(groups["public"], groups["new"])
        balanced.extend(
            r for r in pairs if r[0] != "public" and r[3] in ("self", "balanced")
        )
        for spec in a[name].get("maps", []):
            grids.add(tuple(spec["grid"]))
            if spec["split"] != "public":
                new_grids.add(tuple(spec["grid"]))
    p.check(
        len(p.group(balanced, 2)) == len(new_grids) == 50
        and all(len(p.group(g, 2)) == 10 for g in p.group(balanced, 1).values()),
        "balanced50 coverage",
    )
    out["balanced50"] = summary(balanced, True)
    out["first_five"] = p.counts(all_rows)
    blind = blind_pairs(a["blind"], b["blind"])
    extra_grids = {tuple(m["grid"]) for m in a["blind"]["maps"]}
    p.check(len(extra_grids) == 10 and not (grids & extra_grids), "blind overlap")
    out["blind"] = summary(blind, True)
    out["all_unique_trials"] = p.counts(all_rows + blind)
    pub = [
        r
        for r in all_rows
        if r[0] == "public" and r[3] in ("self", "balanced", "delivery", "neural")
    ]
    p.check(len(pub) == 70 and len(blind) == 50 and len(all_rows) == 360, "cell count")
    pub_result = summary(pub, False)
    pub_result["delta_ci95"]["cross"] = np.quantile(
        draws(pub, 0, 1, np.random.default_rng(2026)), (0.025, 0.975)
    ).tolist()
    mix = weighted(pub_result, out["blind"])
    out["mixed120"] = dict(
        public=pub_result,
        transfer=out["blind"]["transfer"],
        b=mix,
        delta_b_ci95=interval(pub, blind),
        **p.counts(pub + blind),
    )
    for version, run in (("v3", a), ("current", b)):
        record = run["blind"]["versions"]["current"]
        fields = {
            "self": out["blind"]["self"],
            "cross": out["blind"]["cross"],
            "transfer": out["blind"]["transfer"],
            **out["blind"]["partners"],
        }
        for key, score in fields.items():
            p.check(
                isclose(record["score"][key], score[version], abs_tol=1e-10),
                (version, key, "blind score"),
            )
        p.check(
            isclose(record["mixed"], mix[version], abs_tol=1e-10),
            (version, "mixed score"),
        )
    return relabel(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Use the frozen V4 twice, with no file output.",
    )
    args = parser.parse_args()
    old, public, h1 = load(BASELINE)
    new, public2, h2 = load(BASELINE if args.self_test else ROOT)
    p.check(public == public2, "public map mismatch")
    out = compare(old, new, public)
    out["source_sha256"] = dict(v4=h1, current=h2)
    out["policy_sha256"] = dict(
        v4=old["final"]["sha256"], current=new["final"]["sha256"]
    )
    out["notes"] = [
        "All deltas are current (V5) minus V4. The scores first average roles,"
        " then teammates, layouts and families with equal weight at each level.",
        "Transfer assigns equal weights to self and cross. Counts are unweighted.",
        "balanced50 and mixed120 reuse conditions. The latter combines public self,"
        " balanced, delivery, neural with 50 supplemental conditions.",
        "Intervals use 1000 paired draws with seed 2026 on fixed maps and partners.",
        "All results are local tests. The additional ten layouts were evaluated in V4.",
    ]
    if args.self_test:
        p.check(out["all_unique_trials"]["ties"] == 6560, "self-comparison")
        p.check(out["mixed120"]["delta_b_ci95"] == [0, 0], "self interval")
    else:
        p.check(old["final"]["sha256"] != new["final"]["sha256"], "unchanged V4")
        (ROOT / "logs/v5-comparison.json").write_text(
            json.dumps(out, indent=2) + "\n", encoding="utf8"
        )
    for name in ("final", "mixed120"):
        print(name, out[name]["b"], out[name]["delta_b_ci95"])
    for name in ("balanced50", "blind"):
        print(name, out[name]["transfer"])
    print("all", out["all_unique_trials"])


if __name__ == "__main__":
    main()
