"""Create a paired score audit using files in the current script directory."""
from stats import score, rows, D
from collections import defaultdict
from statistics import mean, stdev
import math, json

blocks = [
    ("early", ["first", "fast"]),
    ("late", ["first", "fast"]),
    ("delay", ["first", "second"]),
    ("jam", ["first", "second"]),
    ("smart", ["first", "third"]),
    ("hot", ["first", "third"]),
    ("signal", ["first", "fourth"]),
    ("swap", ["first", "fourth"]),
    ("fit", ["fifth"]),
    ("fit2", ["fifth"]),
    ("prod", ["hold"]),
    ("complex", ["confirm", "extra"]),
]

def audit(m, tags):
    baseline = {}
    seen = set()
    pairs = defaultdict(list)
    for r in rows(tags):
        key = (r["g"], r["f"], r["name"], r["n"], r["offset"])
        if r["mode"] == "base":
            assert key not in baseline
            baseline[key] = r["orders"]
        if r["mode"] != m:
            continue
        assert key in baseline and key not in seen
        seen.add(key)
        assert len(r["orders"]) == len(baseline[key]) == 2*r["n"]
        for label in ("all", r["name"], r["f"]):
            for v, c in zip(baseline[key], r["orders"]):
                pairs[label].append((key[:2], v, c))
    result = {}
    for label, pair in sorted(pairs.items()):
        by_map = defaultdict(list)
        for k, v, c in pair:
            by_map[k].append(c-v)
        avgs = [mean(a) for a in by_map.values()]
        assert len(set(len(a) for a in by_map.values())) == 1
        result[label] = dict(
            maps=len(avgs), episodes=len(pair),
            base=sum(v for k,v,c in pair), candidate=sum(c for k,v,c in pair),
            wins=sum(c>v for k,v,c in pair), losses=sum(c<v for k,v,c in pair),
            delta=sum(c-v for k,v,c in pair),
            mean=round(mean(avgs), 5),
            map_se=round(stdev(avgs) / math.sqrt(len(avgs)), 5) if len(avgs)>1 else None,
        )
    return result

if __name__ == "__main__":
    results = {m:audit(m, tags) for m, tags in blocks}
    expected = [120,120,144,144,192,192,144,144,84,84,240,240]
    for (m, r), n in zip(results.items(), expected):
        print(m,r["all"])
        assert r["all"]["episodes"] == n, "The evaluation is incomplete."
    for tag in ("confirm", "extra"):
        results[tag] = audit("complex", [tag])
    (D/"summary.json").write_text(json.dumps(results, indent=2),encoding="utf8")

