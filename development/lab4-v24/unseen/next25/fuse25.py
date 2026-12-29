"""Secondary two-cohort estimate for the components frozen before both independent groups."""

if __name__=='__main__':
    import resource25
    resource25.wait()
from pathlib import Path
import sys, json

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent))
from metrics import score, RULES, TEST, FAMS


def read(p):
    return json.loads((D / p).read_bytes())


def main():
    first = read("audit-64_96-rule_test-team_united24.json")
    later = read("final25/protocol.json")["baseline"]
    for k in ("v22", "checked_files", "team", "release"):
        assert first[k] == later[k], k
    a = read("blind-both.json")
    b = read("final25/anchor25-united24-combined.json")
    assert (a["baseline"], b["baseline"]) == ("team", "anchor25")
    assert a["variant"] == b["variant"] == "united24"
    rows = []
    take = (
        "j",
        "peer",
        "family",
        "role",
        "episode",
        "base",
        "score",
        "first_change",
        "seed",
        "used",
    )
    for cohort, d in enumerate((a, b)):
        assert len(d["rows"]) == 256
        lo = 64 + cohort * 32
        assert sorted({r["j"] for r in d["rows"]}) == list(range(lo, lo + 32))
        for r in d["rows"]:
            j = r["j"]
            assert r["family"] == FAMS[j % 4] and r["seed"] == 6052991 + 1973 * j
            tag = "rule" if r["peer"] in RULES else "test"
            who = RULES[j % 3] if tag == "rule" else TEST[(j + j // 12 * 5) % len(TEST)]
            assert r["peer"] == who
            rows.append(dict({k: r[k] for k in take}, pool=tag, cohort=cohort))
    assert len({(r["j"], r["role"], r["episode"], r["pool"]) for r in rows}) == 512
    groups = {}
    for key in ("pool", "family", "cohort", "role"):
        groups[key] = {
            tag: score([r for r in rows if r[key] == tag])
            for tag in sorted({r[key] for r in rows})
        }
    overall = score(rows)
    for label, c in [("combined", overall), *groups["pool"].items()]:
        print(label, c, flush=True)
    data = dict(
        baseline="team",
        variant="united24",
        diagnostic=True,
        source=["blind-both.json", "final25/anchor25-united24-combined.json"],
        components=later,
        total=overall,
        groups=groups,
        rows=rows,
    )
    (D / "cohorts64.json").write_text(json.dumps(data, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()

