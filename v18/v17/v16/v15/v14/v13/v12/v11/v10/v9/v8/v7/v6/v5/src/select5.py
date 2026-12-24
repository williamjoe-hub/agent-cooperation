"""Select a longer-horizon response table from paired rollouts on public grids.

A change must deliver more than 0.10 extra orders per episode on average.
When the stochastic backup beats the simpler backup by less than this
margin, prefer the simpler candidate.
"""

from pathlib import Path
import json
import numpy as np
from offline import MAPS, ROOT


def combine(folder):
    old = ROOT / "v4" / "src"
    a, b, c = [
        json.loads((ROOT / "logs" / f"{n}.json").read_bytes())
        for n in ("vs4", "longqtest", "chanceqtest")
    ]
    for key in ["seed", "n", "styles", "maps", "modes"]:
        assert a["config"][key] == b["config"][key] == c["config"][key]
    indices = a["config"]["maps"]
    tables = dict(np.load(old / "values.npz"))
    gate = dict(np.load(old / "gate.npz"))
    num = len(MAPS)
    values = np.zeros((num, 3))
    enabled = gate["enabled"].copy()
    choice = np.zeros(num, dtype="i1")
    for j, i in enumerate(indices):

        def mean(exp):
            hit = exp["results"][j]
            assert hit["spec"] == MAPS[i]
            x = np.array(
                [hit["raw"][key]["2"]["orders"] for key in exp["config"]["styles"]]
            )
            assert x.shape == (3, 20)
            return x.mean()

        base, long, chance = values[i] = [mean(o) for o in (a, b, c)]
        if chance > max(base, long) + 0.10:
            choice[i] = 2
        elif long > base + 0.10:
            choice[i] = 1
        if choice[i]:
            data = "longq" if choice[i] == 1 else "chanceq"
            with np.load(ROOT / "build" / f"{data}.npz") as f:
                for key in ["a", "q", "key", "board"]:
                    tables[key + str(i)] = f[key + str(i)]
            enabled[i] = True
        print(MAPS[i]["id"], np.round(values[i], 3), choice[i])
    # Preserve training order so NPZ iteration remains identical to the source.
    np.savez_compressed(folder / "values.npz", **tables)
    np.savez_compressed(
        folder / "gate.npz", enabled=enabled, choice=choice, empirical=values
    )


if __name__ == "__main__":
    combine(ROOT / "src")
