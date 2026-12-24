"""Local weighted score attribution from frozen paired logs. No simulation."""

from collections import Counter, defaultdict
import json
from math import fsum, isclose
from statistics import fmean

import paired as p
from v5stats import BASELINE, ROOT, blind_pairs, digest, load


def analyze(rows, seeds, independent=False):
    # Each family has equal weight. Public families contain 1 to 3 maps.
    groups = p.group(rows, 0)
    if independent:
        split_weights = {"blind": (0.5, 0.5)}
    else:
        (generated,) = groups.keys() - {"public"}
        split_weights = {"public": (2 / 7, 3 / 7), generated: (1 / 7, 1 / 7)}
    p.check(groups.keys() == split_weights.keys(), "splits")
    cells = []
    for split, block in groups.items():
        layouts = p.group(block, 2)
        p.check(len(layouts) == 10, split)
        sizes = Counter(g[0][1] for g in layouts.values())
        p.check(set(sizes) == set(p.FAMILIES), "families")
        for layout, sample in layouts.items():
            (ref,) = [fmean(row[6]) for row in sample if row[3] == "self"]
            for _, family, _, partner, role, old, new in sample:
                # The neural teammate on public maps has its own seed stream.
                w_self, w_cross = split_weights[split]
                weight = (w_self if role == -1 else w_cross / (len(sample) - 1)) / (
                    len(sizes) * sizes[family]
                )
                streams = seeds[layout, partner, role]
                pairs = list(zip(old, new, streams, strict=True))
                cells.append(
                    dict(
                        split=split,
                        family=family,
                        layout=layout,
                        partner=partner,
                        seat=role,
                        weight=weight,
                        v4=fmean(old),
                        v5=fmean(new),
                        contribution=weight * (fmean(new) - fmean(old)),
                        self_gap=weight * (ref - fmean(new)),
                        wins=sum(b > a for a, b, _ in pairs),
                        losses=sum(b < a for a, b, _ in pairs),
                        ties=sum(a == b for a, b, _ in pairs),
                        zeros4=old.count(0),
                        zeros5=new.count(0),
                        zero_seeds=[s for _, b, s in pairs if b == 0],
                        declines=[[s, a, b] for a, b, s in pairs if b < a],
                    )
                )

    def summary(items):
        acc = {
            key: sum(c[key] for c in items)
            for key in ("wins", "losses", "ties", "zeros4", "zeros5")
        }
        for k in ("weight", "contribution", "self_gap"):
            acc[k] = fsum(c[k] for c in items)
        for k in ("v4", "v5"):
            acc[k] = fsum(c[k] * c["weight"] for c in items) / acc["weight"]
        return acc

    out = {"total": summary(cells)}
    p.check(isclose(out["total"]["weight"], 1), "weight normalization")
    for keys in (
        "split partner",
        "split partner seat",
        "split family partner",
        "layout",
        "partner",
    ):
        bins = defaultdict(list)
        for c in cells:
            bins["/".join(str(c[key]) for key in keys.split())].append(c)
        out[keys.replace(" ", "_")] = {k: summary(v) for k, v in sorted(bins.items())}
    out["cells"] = sorted(cells, key=lambda c: -c["self_gap"])
    return out


def main():
    a, public, _ = load(BASELINE)
    b, maps, _ = load(ROOT)
    p.check(maps == public, "public layouts")
    log = ROOT / "logs"
    x = json.loads((log / "independent.json").read_bytes())
    p.check(x["script_sha256"] == digest(ROOT / "src/independent.py"), "script")
    for v, runs in (("v4", a), ("v5", b)):
        p.check(x["agents"][v] == runs["heldout"]["sha256"], (v, "snapshot"))

    def ind(v):
        return dict(maps=x["maps"], versions=dict(current=x["versions"][v]))

    independent = blind_pairs(ind("v4"), ind("v5"))
    final = p.paired("final", a["final"], b["final"], public)
    mixed = [r for r in final if r[0] == "public" and r[3] != "patient"]
    mixed += p.paired("heldout", a["heldout"], b["heldout"], public)
    mixed += blind_pairs(a["blind"], b["blind"])
    raw = b["final"]["rows"] + b["heldout"]["rows"]
    raw += b["blind"]["versions"]["current"]["rows"] + x["versions"]["v5"]["rows"]
    seeds = {(r["map"], r["partner"], r["role"]): r["env_seeds"] for r in raw}
    p.check(len(raw) == len(seeds) == 260, "disjoint conditions")
    results = dict(
        final=analyze(final, seeds),
        mixed120=analyze(mixed, seeds),
        independent=analyze(independent, seeds, independent=True),
    )
    check = json.loads((log / "v5-comparison.json").read_bytes())
    for name, data in results.items():
        total = data["total"]
        for v, label in (("v4", "v4"), ("v5", "current")):
            score = (
                x["versions"][v]["metrics"]["transfer"]
                if name == "independent"
                else check[name]["b"][label]
            )
            p.check(isclose(total[v], score), (name, v))
        p.check(isclose(total["v5"] - total["v4"], total["contribution"]), name)
        print(name, total)
    results["notes"] = [
        "Separate local suites. Public cells overlap between final and mixed120.",
        "V4 and V5 use paired episodes. Counts are unweighted. Seat -1 means self.",
        "v4 and v5 are conditional weighted means. Contribution sums to the total score delta.",
        "self_gap = weight * (V5 self mean on the same map - V5 cell mean).",
        "This signed descriptive gap is neither an achievable gain nor a causal effect.",
        "Independent reports transfer only. Its generated layouts carry split label blind.",
        "declines records [environment seed, V4 orders, V5 orders].",
    ]
    (log / "breakdown5.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
