"""Pair the frozen intermediate and final evaluation arrays by condition and seed."""

from pathlib import Path
import json
from hashlib import sha256
from results import validate, summarize
from arena.common import read_json, write_json
from benchmark import ROOT


def compare(suite):
    prior = read_json(ROOT / "previous" / "logs" / f"{suite}.json")
    current = read_json(ROOT / "logs" / f"{suite}.json")
    for folder, dataset in ((ROOT, current), (ROOT / "previous", prior)):
        record = read_json(folder / "logs" / "verify.json")
        assert dataset["sha256"] == {
            "src/" + f: h for f, h in record["files_sha256"].items()
        }
    a = validate(prior)
    b = validate(current)
    stats = summarize(current, prior)
    assert a.keys() == b.keys()
    for f, h in prior["sha256"].items():
        if f == "src/response.npz":
            continue
        source = ROOT / "previous" / f
        if not source.is_file():
            source = ROOT / f
        assert sha256(source.read_bytes()).hexdigest() == h, source
    cases = []
    for key, row in a.items():
        for feature in ("env_seeds", "seeds0", "seeds1", "swap_starts", "random_spawn"):
            assert row[feature] == b[key][feature]
        for i, x in enumerate(row["orders"]):
            y = b[key]["orders"][i]
            if not min(x, y):
                cases.append(
                    dict(
                        condition=key,
                        episode=i,
                        env_seed=row["env_seeds"][i],
                        before=x,
                        after=y,
                    )
                )
    return dict(
        conditions=stats["verdict"],
        delta=stats["delta"]["scores"],
        ci95=stats["delta_ci95"],
        zeros=cases,
        changed=[d for d in stats["condition_deltas"] if d["delta"] != 0],
        steps=current["episodes"] * 400 * len(b),
    )


if __name__ == "__main__":
    comparison = {name: compare(name) for name in ("final", "fresh", "extra")}
    write_json(ROOT / "logs/regression.json", comparison)
    for name, v in comparison.items():
        print(name, v["delta"], v["conditions"], v["zeros"])
