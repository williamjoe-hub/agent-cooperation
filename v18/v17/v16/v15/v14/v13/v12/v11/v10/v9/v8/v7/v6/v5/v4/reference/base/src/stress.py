"""Paired counterfactual on the weakest public condition, with fixed seeds."""

from evaluate import LOG, read_json, write_json, rollout
from arena.engine import Engine
from submission import PROFILES


def main():
    full = read_json(LOG / "final.json")
    target = min((r for r in full["rows"] if r["split"] == "public"), key=lambda r: r["mean"])
    spec = next(m for m in full["maps"] if m["id"] == target["map"])
    engine = Engine(spec)
    rows = []
    frozen = PROFILES[target["option"]]
    for lead in (frozen[0], 0, 3, 9, 20):
        PROFILES_LOCAL = ((lead, *frozen[1:]),)
        # Change only the lead time. This isolated process never updates the archive.
        import submission

        submission.PROFILES = PROFILES_LOCAL
        cases = [
            dict(r, policy="threshold", option=0, lead=lead)
            for r in full["rows"]
            if r["map"] == target["map"]
        ]
        for row in cases:
            row.pop("act_seconds")
            row.pop("max_batch_seconds")
        rollout(engine, cases)
        rows.extend(cases)
        weak = next(
            r for r in cases if r["partner"] == target["partner"] and r["role"] == target["role"]
        )
        if lead == frozen[0]:
            assert weak["orders"] == target["orders"]
        print(lead, weak["mean"], weak["orders"], [r["mean"] for r in cases])
    write_json(LOG / "stress.json", dict(target=target, profile=frozen, rows=rows))


if __name__ == "__main__":
    main()
