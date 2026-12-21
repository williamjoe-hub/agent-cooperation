"""Produce all numerical tables from per-episode measurements."""

from pathlib import Path
import json
from collections import defaultdict
import numpy as np
from arena.maps import FAMILIES

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "logs"


def mean(items):
    return float(np.mean(list(items)))


def group(rows, key):
    out = defaultdict(list)
    for row in rows:
        out[row[key]].append(row)
    return out


def by_family(rows, metric="mean"):
    # Every layout has exactly the same partner × role cells in a suite.
    return {
        f: mean(mean(r[metric] for r in data) for data in group(family, "map").values())
        for f, family in group(rows, "family").items()
    }


def pool(rows):
    result = {}
    for label, cond in [("self", lambda r: r["role"] == -1), ("cross", lambda r: r["role"] != -1)]:
        subset = [r for r in rows if cond(r)]
        result[label] = mean(by_family(subset).values())
        result[label + "_zero"] = mean(by_family(subset, "zero_rate").values())
        result[label + "_sd"] = mean(by_family(subset, "std").values())
        result[label + "_family"] = by_family(subset)
    result["dev"] = 0.4 * result["self"] + 0.6 * result["cross"]
    return result


def metrics(rows):
    public, new = [pool(group(rows, "split")[s]) for s in ("public", "new")]
    transfer = (new["self"] + new["cross"]) / 2
    b = (2 * public["self"] + 3 * public["cross"] + 2 * transfer) / 7
    return dict(public=public, new=new, transfer=transfer, b=b)


def bootstrap(rows, reps=1000, seed=2026):
    # Match episode indices across roles and partners within a layout.
    rng = np.random.default_rng(seed)
    result = np.zeros(reps)
    for split, data in group(rows, "split").items():
        for family in group(data, "family").values():
            maps = group(family, "map")
            for block in maps.values():
                x = np.array([r["orders"] for r in block])
                inds = rng.integers(0, x.shape[1], (reps, x.shape[1]))
                one = x[[r["role"] == -1 for r in block]].mean(axis=0)
                two = x[[r["role"] != -1 for r in block]].mean(axis=0)
                joint = (2 * one + 3 * two) if split == "public" else (one + two)
                result += joint[inds].mean(axis=1) / (7 * len(maps) * len(FAMILIES))
    return np.quantile(result, [0.025, 0.975]).tolist()


def read(name):
    return json.loads((DIR / name).read_text(encoding="utf-8"))["rows"]


def main():
    summary = {}
    if (DIR / "ablation.json").exists():
        abl = read("ablation.json")
        models = {p: pool(g) for p, g in group(abl, "policy").items()}
        summary["models"] = models
        summary["variants"] = {}
        for v in ("base", "A", "B", "AB"):
            runs = [models[f"{v}_{s}"] for s in (17, 43, 89)]
            values = {}
            for metric in (
                "self",
                "cross",
                "dev",
                "self_zero",
                "cross_zero",
                "self_sd",
                "cross_sd",
            ):
                samples = [r[metric] for r in runs]
                values[metric] = [mean(samples), float(np.std(samples, ddof=1))]
            summary["variants"][v] = values
            print(v, values["dev"])
        for label, m in models.items():
            print(label, "self %.4f cross %.4f dev %.4f" % (m["self"], m["cross"], m["dev"]))
    if (DIR / "final.json").exists():
        rows = read("final.json")
        assert len(rows) == 140 and all(len(r["orders"]) == 16 for r in rows)
        summary["final"] = metrics(rows)
        summary["b_ci"] = bootstrap(rows)
        for split, part in group(rows, "split").items():
            summary[split + "_matrix"] = {
                p: {
                    role: mean(by_family(cell).values())
                    for role, cell in group(block, "role").items()
                }
                for p, block in group(part, "partner").items()
            }
        print(
            json.dumps(
                {k: v for k, v in summary.items() if k not in ("models", "variants")}, indent=2
            )
        )
    if (DIR / "holdout.json").exists():
        extra = read("holdout.json")
        summary["holdout"] = {p: pool(block) for p, block in group(extra, "policy").items()}
    if (DIR / "stress.json").exists():
        summary["lead_time"] = {
            h: pool(block) for h, block in group(read("stress.json"), "lead").items()
        }
    if all((DIR / f).exists() for f in ("holdout.json", "traffic.json", "final.json")):
        original = [
            dict(r, trigger=-1)
            for r in read("final.json") + read("holdout.json")
            if r["policy"] == "final" and r["family"] == "multiroom"
        ]
        test = [r for r in original + read("traffic.json") if r["role"] != -1]
        summary["traffic"] = {
            t: {
                s: {
                    "cross": mean(r["mean"] for r in subset),
                    "zero_count": sum(r["orders"].count(0) for r in subset),
                }
                for s, subset in group(block, "split").items()
            }
            for t, block in group(test, "trigger").items()
        }
    (DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
