"""Recalculate the paired local metrics from saved orders. Runs no environment."""
from collections import Counter, defaultdict
from math import isclose
from statistics import mean
from release import ROOT, check, read, snapshot

LOGS = ROOT / "logs"
NAMES = {"gale": "gale", "iris": "lab4-v27", "summit": "lab4-v26"}


def score(run):
    groups = defaultdict(list)
    cases = {}
    for row in run["rows"]:
        m, part, family = (row[k] for k in ("map", "split", "family"))
        role = row["role"]
        key = (m, row["partner"], role)
        check(key not in cases, f"Duplicate condition {key}")
        cases[key] = [row[k] for k in ("split", "family", "env_seeds", "seeds0", "seeds1")]
        orders = row["orders"]
        check(len(orders) == 16 and all(type(n) is int and n >= 0 for n in orders), str(key))
        check(mean(orders) == row["mean"], f"Order mean mismatch {key}")
        check(role in (-1, 0, 1) and (role == -1) == (row["partner"] == "self"), str(key))
        groups[part, family, m, role == -1].append(mean(orders))
    check(len(cases) == 120, "Incomplete suite")
    check(Counter(part for part, _, _, _ in groups) == {"public": 20, "new": 20}, "Bad split")
    families = defaultdict(list)
    for (part, fam, m, own), values in groups.items():
        check(len(values) == (1 if own else 6 if part == "public" else 4), f"Missing roles {m}")
        families[part, own, fam].append(mean(values))
    check(len(families) == 20, "Missing map family")

    def block(part, own):
        by_family = [mean(v) for (p, o, f), v in families.items() if (p, o) == (part, own)]
        check(len(by_family) == 5, f"Bad group count {part}")
        return mean(by_family)

    own, cross = block("public", True), block("public", False)
    transfer = (block("new", True) + block("new", False)) / 2
    total = (2 * own + 3 * cross + 2 * transfer) / 7
    return dict(overall=total, self=own, cross=cross, transfer=transfer), cases


def main():
    print("suite   policy   overall     self    cross transfer")
    for suite in ("harbor", "opal"):
        locked = read(LOGS / f"{suite}-locked.json")
        paired = None
        result = {}
        for tag, version in NAMES.items():
            run = read(LOGS / f"{tag}-{suite}.json")
            check(run["archive"] == snapshot(version)[1]["sha256"], f"Wrong archive {tag}")
            check(all(run[k] == v for k, v in locked.items()), f"Wrong suite {suite}")
            result[tag], cases = score(run)
            identity = (cases, run["actors"], run["code"])
            check(paired is None or paired == identity, f"Unpaired conditions {tag}")
            paired = identity
            print(f"{suite:7} {tag:7}", " ".join(f"{v:8.4f}" for v in result[tag].values()))
        for tag, ref in (("gale", "iris"), ("gale", "base"), ("iris", "base")):
            saved = read(LOGS / f"{tag}-{suite}-vs-{ref}.json")["blocks"]
            for side, name in (("base", "summit" if ref == "base" else ref), ("new", tag)):
                for metric, val in result[name].items():
                    check(isclose(val, saved[metric][side], rel_tol=1e-12), f"{name} {metric} differs")


if __name__ == "__main__":
    main()
