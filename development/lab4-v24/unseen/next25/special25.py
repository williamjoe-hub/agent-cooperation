"""Check a narrow release on existing independent development geometries without outcome selection."""

if __name__ == "__main__":
    import resource25

    resource25.wait()
from paired25 import *
from doors25 import opportunities
import accelerated25 as fast
import audit25, rare25, hall25
from safebench25 import clean
from collections import Counter


def cases(source):
    test = hall25 if source == "stoves" else rare25
    root = D / "stoves" / "rare" if source == "stoves" else D / "rare"
    where = root / (
        "geometry-0_64-0_1.json" if source == "stoves" else "geometry-0_64-0_5.json"
    )
    groups = (
        ["primitive", "direct"]
        if source == "stoves"
        else ["primitive", "direct", "rule"]
    )
    entries = json.loads(where.read_bytes())
    for row in entries:
        if not row["usable"]:
            continue
        u, n, seed = row["u"], row["n"], row["seed"]
        assert n < 64 and seed == test.seed(n, u)
        spec = test.source(n, u)
        assert test.geometry(spec)[1]
        bench.layout = audit25.layout = lambda j: test.source(j, u)
        bench.trial = (
            lambda j, name, count, var: root
            / f"{test.seed(j, u)}-{name}-{count}-{var}.dat"
        )
        for pool in groups:
            who = rare25.partners(n, u, pool)
            a = read(bench.trial(n, who, 2, "aisle25"))
            assert a["m"] == spec
            yield a, n, u, seed, pool, who


def main():
    source, models = sys.argv[1:3]
    assert source in ("stoves", "rare")
    check = "verify" in sys.argv[3:]
    forecast = "only" in sys.argv[3:]
    variants = models.split(",")
    machine = bench.agent()
    bench.install = fast.install
    bench.Episode.__init__ = fast.init
    bench.Agent.act_batch = fast.act
    os.environ["SCREEN"] = "1"
    os.environ["REFERENCE"] = "aisle25"
    os.environ.pop("FAST", None)
    folder = D / "doors"
    folder.mkdir(exist_ok=True)
    sets = {v: [] for v in variants}
    verified = {v: Counter() for v in variants}
    start = time.perf_counter()
    for a, j, u, seed, pool, who in cases(source):
        k = core.kitchen(initial(a["m"], 0))
        for var in variants:
            if free_virtual() < 2048:
                clean()
                resource25.wait()
            name, _, mode = var.partition("-")
            module = importlib.import_module(name)
            module.MODE = int(mode or 0)
            actions = [
                opportunities(k, tr, v // 2, module) for v, tr in enumerate(a["traces"])
            ]
            n = sum(t is not None for t in actions)
            if n and not forecast:
                b = bench.run(machine, j, who, 2, var)
                if check:
                    verified[var].update(audit25.verify(b))
            else:
                b = a
            scored = compare(a, b, pool)
            for row, hook in zip(scored, actions):
                row.update(
                    j=seed, seed=seed, n=j, u=u, family=a["m"]["family"], proposal=hook
                )
                if not hook:
                    assert row["first_change"] is None
                elif row["first_change"] is not None:
                    assert row["first_change"] >= hook["time"]
            sets[var].extend(scored)
            if n:
                print(
                    "trigger",
                    seed,
                    pool,
                    who,
                    var,
                    n,
                    a["scores"],
                    b["scores"],
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
        clean()
    for var, rows in sets.items():
        summary = report(rows, "aisle25", var, source)
        active = [r for r in rows if r["proposal"] is not None]
        hands = Counter(
            f"{c['proposal']['hand']}/{c['proposal']['peer']}" for c in active
        )
        summary.update(
            affected=len(active),
            source=source,
            controls="geometry only",
            verified=verified[var],
            proposal_only=forecast,
            hands=hands,
        )
        name = folder / f"{source}-{var}{'-forecast' if forecast else ''}.json"
        name.write_text(json.dumps(summary, indent=1), encoding="utf8")
        print(source, var, summary["total"], len(active), hands, flush=True)


if __name__ == "__main__":
    main()
