"""Summarize paired transfer trials without pooling unequal starts."""

import json, sys
from pathlib import Path
from statistics import mean

D = Path(__file__).resolve().parent


def summary(rows):
    old = [v for r in rows for v in r["exact"]["orders"]]
    new = [v for r in rows for v in r["transfer8"]["orders"]]
    ds = [v - u for u, v in zip(old, new, strict=True)]
    return dict(
        maps=len(rows),
        pairs=len(ds),
        old=mean(old),
        new=mean(new),
        change=mean(ds),
        net=sum(ds),
        w=sum(d > 0 for d in ds),
        l=sum(d < 0 for d in ds),
        ties=ds.count(0),
        peak=max(r["transfer8"]["max_batch"] for r in rows),
        total_peak=max(r["transfer8"]["total"] for r in rows),
        changes_peak=max(
            max(r["transfer8"]["tail_calls"][1], r["transfer8"]["tail_calls"][3])
            for r in rows
        ),
    )


if __name__ == "__main__":
    rows = json.loads(
        (D / ((sys.argv[1] if len(sys.argv) > 1 else "paired") + ".json")).read_bytes()
    )
    assert len({(r["family"], r["seed"]) for r in rows}) == len(rows)
    print("overall", summary(rows))
    for f in sorted({r["family"] for r in rows}):
        print(f, summary([r for r in rows if r["family"] == f]))
