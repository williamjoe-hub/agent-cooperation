"""Inspect paired scores by partner for one or more public-board batches."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--file", type=Path, default=Path(__file__).with_name("result.json"))
    a = p.parse_args()
    rows = json.loads(a.file.read_bytes())
    stats = defaultdict(list)
    for key, (left, right) in rows.items():
        index, name = key.split("/")
        if int(index) not in a.batch:
            continue
        assert len(left) == len(right)
        pairs = list(zip(left, right))
        stats[name].extend(pairs)
        stats["all"].extend(pairs)
    print(
        "partner        n     base    new   gain  wins  ties  losses  zero before/after"
    )
    for name in sorted(stats, key=lambda x: (x == "all", x)):
        values = stats[name]
        n = len(values)
        a0 = sum(a for a, b in values) / n
        a1 = sum(b for a, b in values) / n
        win = sum(a < b for a, b in values)
        loss = sum(a > b for a, b in values)
        z0 = sum(a == 0 for a, b in values)
        z1 = sum(b == 0 for a, b in values)
        print(
            f"{name:<12} {n:3d}  {a0:7.3f} {a1:6.3f} {a1 - a0:+6.3f} {win:5d} {n - win - loss:5d} {loss:6d}      {z0:3d}/{z1:3d}"
        )


if __name__ == "__main__":
    main()
