"""Estimate the mean order return of using the response graph in each public context.

For the paired comparison, require over 0.10 additional orders/game before
switching away from the rolling planner. The two seats have equal weight.
"""

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def fit(source, output):
    data = json.loads(source.read_bytes())
    maps = json.loads((ROOT / "public-maps.json").read_bytes())
    assert [r["spec"] for r in data["results"]] == maps
    assert data["config"]["n"] % 4 == 0
    values = []
    for result in data["results"]:
        pair = result["raw"]["balanced"]
        outcomes = np.array([pair[m]["orders"] for m in ("0", "2")])
        assert outcomes.shape == (2, data["config"]["n"])
        values.append(outcomes.mean(axis=1))
    means = np.array(values)
    enabled = means[:, 1] > means[:, 0] + 0.10
    np.savez_compressed(output, mean=means, enabled=enabled)
    for m, vals, flag in zip(maps, means, enabled):
        print(m["id"], round(vals[1] - vals[0], 3), bool(flag))


if __name__ == "__main__":
    fit(ROOT / "logs" / "select.json", ROOT / "src" / "gate.npz")
