"""Paired results for the public counter relay. Score only complete matched runs."""
from stats import rows, D
from collections import defaultdict
import json
def audit(tags, modes):
    out = defaultdict(lambda: defaultdict(lambda: dict(n=0, base=0, candidate=0, wins=0, losses=0)))
    ref = {}
    for r in rows(tags):
        key = r["f"], r["g"], r["offset"], r["n"], r["name"]
        if r["mode"] == "base":
            ref[key] = r["orders"]
            continue
        if r["mode"] not in modes:
            continue
        assert key in ref
        label = "greedy" if r["name"] in ("balanced","patient","delivery") else "learned"
        for bucket in ("total", label, r["name"]):
            s = out[r["mode"]][bucket]
            assert len(r["orders"]) == len(ref[key]) == 2*r["n"]
            for v, c in zip(ref[key], r["orders"]):
                s["n"] += 1
                s["base"] += v
                s["candidate"] += c
                s["wins"] += c > v
                s["losses"] += c < v
            s["delta"] = s["candidate"] - s["base"]
    return out
if __name__ == "__main__":
    rows_out = dict(
        dev = audit(["base","run1","run2"],{"push","light","quota","central","one"}),
        hold = audit(["hold"],{"central","guard"}),
        verify = audit(["verify"],{"safe","timid"}),
    )
    for stage, d in rows_out.items():
        for mode, record in d.items():
            print(stage, mode, record["total"], record.get("learned"))
            assert record["total"]["n"] == {"dev":48, "hold":78, "verify":52}[stage]
    reference = {r["name"]:r["orders"] for r in rows(["hold"]) if r["mode"] == "guard"}
    actual = {r["name"]:r["orders"] for r in rows(["exact"]) if r["mode"] == "safe"}
    assert len(actual)==13 and actual == reference
    rows_out["production"] = audit(["hold","exact","verify"], {"safe"})
    print("production", rows_out["production"]["safe"]["learned"], rows_out["production"]["safe"]["greedy"])
    (D/"summary.json").write_text(json.dumps(rows_out,indent=2), encoding="utf8")

