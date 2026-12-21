"""Paired changes on the V5 development panel and V5 stress panels."""

from pathlib import Path
import json
from collections import defaultdict
import numpy as np
import legacy6 as l
from arena.maps import FAMILIES
from arena.common import read_json, write_json
from evaluate import sha

R = l.R
L = R / "logs"


def analyze(ref, cur, parts, rng, self_share=0.5):
    buckets = defaultdict(list)
    for a, b in zip(ref, cur, strict=True):
        assert all(a[k] == b[k] for k in l.fields)
        assert len(a["orders"]) == len(b["orders"]) == 16
        assert all(type(v) is int and 0 <= v <= 40 for r in [a, b] for v in r["orders"])
        assert all(float(np.mean(r["orders"])) == r["mean"] for r in [a, b])
        buckets[a["map"]].append((a, b))
    assert len(buckets) == 10
    table = {}
    stacked = []
    for f in FAMILIES:
        names = sorted(
            name for name, rows in buckets.items() if rows[0][0]["family"] == f
        )
        assert names
        for name in names:
            rows = sorted(buckets[name], key=lambda r: (r[0]["partner"], r[0]["role"]))
            assert [(a["partner"], a["role"]) for a, b in rows] == sorted(
                (p, r) for p in parts for r in ([-1] if p == "self" else [0, 1])
            )
            z = np.asarray([[r["orders"] for r in pair] for pair in rows])
            draws = {}
            for i, (a, b) in enumerate(rows):
                seeds = tuple(tuple(a[k]) for k in ("env_seeds", "seeds0", "seeds1"))
                if seeds not in draws:
                    draws[seeds] = rng.integers(16, size=(2000, 16))
                samples = draws[seeds]
                stacked.append(
                    (
                        name,
                        a["family"],
                        a["partner"],
                        a["role"],
                        z[i],
                        z[i][:, samples].mean(axis=-1),
                    )
                )

    def measure(chosen, agg=False):
        subset = [x for x in stacked if chosen(*x[:4])]
        val = np.stack([x[4] for x in subset])
        draws = np.stack([x[5] for x in subset])
        raw = np.concatenate([val.mean(axis=2, keepdims=True), draws], axis=2)

        def weight(cell):
            name, f, p, r = cell[:4]
            base = self_share if agg and p == "self" else 1 - self_share if agg else 1.0
            n = len({x[0] for x in subset if x[1] == f})
            k = sum(
                1
                for x in subset
                if x[0] == name and (not agg or (p == "self") == (x[2] == "self"))
            )
            return base / (n * k)

        w = np.asarray(list(map(weight, subset)))
        levels = np.average(raw, axis=0, weights=w)
        old, new = val[:, 0], val[:, 1]
        dist = levels[1] - levels[0]
        d = dict(
            v5=float(levels[0, 0]),
            v6=float(levels[1, 0]),
            delta=float(dist[0]),
            delta_ci95=np.quantile(dist[1:], [0.025, 0.975]).tolist(),
            episodes=int(old.size),
            wins=int((new > old).sum()),
            ties=int((old == new).sum()),
            losses=int((new < old).sum()),
            zero_v5=int((old == 0).sum()),
            zero_v6=int((new == 0).sum()),
            resolved=int(((new > 0) & (old == 0)).sum()),
            introduced=int(((new == 0) & (old > 0)).sum()),
        )
        return d, levels

    has_self = "self" in parts
    table, draw = measure(lambda *x: True, has_self)
    table["cross"], c = measure(lambda name, f, p, r: p != "self")
    if has_self:
        table["self"], s = measure(lambda name, f, p, r: p == "self")
    table["partners"] = {p: measure(lambda n, f, k, r: k == p)[0] for p in parts}
    table["by_map"] = {
        name: measure(lambda n, *x: n == name, has_self)[0] for name in sorted(buckets)
    }
    table["by_family"] = {
        family: measure(lambda n, f, k, r: f == family, has_self)[0]
        for family in FAMILIES
    }
    return table, draw, c, s if has_self else None


def main():
    x = read_json(L / "legacy6.json")
    assert x["hashes"] == l.h.fingerprint(R / "src")
    for n, h in x["sources"].items():
        assert h == sha(R / "v5/logs" / f"{n}.json")
    for n, h in x["tests"].items():
        assert h == sha(R / "src" / n)
    current = read_json(L / "final.json")
    old = read_json(R / "v5/logs/final.json")
    for n, v in current["sha256"].items():
        assert sha(R / n) == v
    for n, v in old["sha256"].items():
        assert sha(R / "v5" / n) == v
    full = read_json(L / "results-final.json")
    assert full["source_log_sha256"] == sha(L / "final.json")
    assert current["maps"] == old["maps"]
    ref, now = {}, x["suites"]
    for key in l.sets:
        ref[key] = sum(
            [rows for name, i, spec, rows in l.original() if name == key], []
        )
    d = {}
    vals = {}
    rng = np.random.default_rng(20261220)
    for n in l.sets:
        d[n], vals[n], _, _ = analyze(
            ref[n],
            now[n],
            ["neural"] if n == l.sets[0] else ["self", "balanced", "neural"],
            rng,
        )

    def pub(j):
        return [
            t for t in j["rows"] if t["split"] == "public" and t["partner"] != "patient"
        ]

    d["known_mix"], _, cross, sp = analyze(
        pub(old) + ref[l.sets[0]],
        pub(current) + now[l.sets[0]],
        ["self", "neural", "balanced", "delivery"],
        rng,
        2 / 5,
    )
    b = (sp * 2 + cross * 3 + vals["blind"] * 2) / 7
    d["mixed120"] = dict(
        v5=float(b[0, 0]),
        v6=float(b[1, 0]),
        delta=float(b[1, 0] - b[0, 0]),
        delta_ci95=np.quantile(b[1, 1:] - b[0, 1:], [0.025, 0.975]).tolist(),
    )
    assert abs(b[0, 0] - 12.179761904761904) < 1e-8
    for suffix in [
        "episodes",
        "wins",
        "ties",
        "losses",
        "zero_v5",
        "zero_v6",
        "resolved",
        "introduced",
    ]:
        d["mixed120"][suffix] = d["known_mix"][suffix] + d["blind"][suffix]
    for k in d:
        print(
            k,
            *(round(d[k][x], 5) for x in ("v5", "v6", "delta")),
            d[k]["zero_v5"],
            d[k]["zero_v6"],
        )
    d["learned_all"] = {}
    all_old = sum([ref[k] for k in l.sets], [])
    all_new = sum([now[k] for k in l.sets], [])
    neural = np.array(
        [
            [u["orders"], v["orders"]]
            for u, v in zip(all_old, all_new)
            if u["partner"] == "neural"
        ]
    )
    assert neural.shape == (60, 2, 16)
    a, b = neural[:, 0], neural[:, 1]
    d["learned_all"] = dict(
        episodes=int(a.size),
        v5=float(a.mean()),
        v6=float(b.mean()),
        wins=int((b > a).sum()),
        ties=int((b == a).sum()),
        losses=int((b < a).sum()),
        zero_v5=int((a == 0).sum()),
        zero_v6=int((b == 0).sum()),
    )
    print("neural on all 30 maps, unweighted", d["learned_all"])
    d["runtime_max"] = {
        k: max(r[k] for r in all_new + current["rows"])
        for k in ["init_seconds", "max_batch_seconds", "act_seconds"]
    }
    d["sources"] = {
        n: sha(L / n) for n in ["legacy6.json", "results-final.json", "final.json"]
    }
    write_json(L / "legacy-comparison6.json", d)


if __name__ == "__main__":
    main()
