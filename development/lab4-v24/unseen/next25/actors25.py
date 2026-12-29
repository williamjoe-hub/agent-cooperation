"""Weak independent learned partners trained from the current map, no deployment dependency."""

if __name__ == "__main__":
    import resource25

    resource25.wait()
from paired25 import *
import audit25, accelerated25 as fast
from safebench25 import clean
import lazy25, service22, play19
from collections import Counter

repo = D / "feedback"
own = repo / "partners"
records = repo / "samples"
for p in (repo, own, records):
    p.mkdir(exist_ok=True)
old_train = bench.train_peer


def actor(j, name, seeds, i):
    if j < 8:
        return old_train(j, name, seeds, i)
    import fixed, adjust

    fixed.D = adjust.D = own
    spec = layout(j)
    fixed.W = (72, 88, 64, 96)[j % 4]
    fixed.N = 17 + (j * 5) % 10
    fixed.EPOCHS = 18 + (j * 3) % 7
    adjust.N = 12 + (j * 3) % 5
    adjust.UPDATES = 8 + (j * 2) % 5
    if not (own / f"map{j}.json").exists():
        resource25.wait()
        fixed.train(j, 104683, spec)
    if name == "adjusted" and not (own / f"rl{j}.json").exists():
        resource25.wait()
        adjust.fit(j, 130127, spec)
    return fixed.Fixed(name, j, seeds, i)


def dest(j, name, n, var):
    if var == "united24" and j < 8 and name == "adjusted":
        return trial(j, name, n, var)
    return records / f"{j}-{name}-{n}-{var}.dat"


def load_board(j, pool, n, model, variants, watch, checks):
    who = pool
    os.environ["REFERENCE"] = "united24"
    os.environ["SCREEN"] = "1"
    a = bench.run(model, j, who, n, "aisle25")
    if watch:
        checks["aisle25"].update(audit25.verify(a))
    os.environ["REFERENCE"] = "aisle25"
    entries = []
    for var in variants:
        if free_virtual() < 2048:
            clean()
            resource25.wait()
        b = bench.run(model, j, who, n, var)
        if watch:
            checks[var].update(audit25.verify(b))
        entries.append(b)
    return a, entries


def main():
    maps, pools, models = sys.argv[1:4]
    variants = models.split(",")
    n = 2
    verify = "verify" in sys.argv[4:]
    selected = ranges(maps)
    assert all(j in range(32) or 176 <= j < 208 for j in selected)
    if any(j >= 176 for j in selected):
        assert len(variants) == 1 and verify
        var = variants[0]
        lock = repo / "confirm.json"
        protocol = dict(
            maps=selected,
            pools=pools,
            model=var,
            sha256=audit25.digest(D / (var.partition("-")[0] + ".py")),
            seed=130127,
            ref="aisle25",
        )
        if lock.exists():
            assert protocol == json.loads(lock.read_bytes())
        else:
            lock.write_text(json.dumps(protocol, indent=1), encoding="utf8")
    bench.train_peer = audit25.train_peer = actor
    bench.trial = dest
    bench.install = fast.install
    bench.Episode.__init__ = fast.init
    bench.Agent.act_batch = fast.act
    service22.load = lazy25.service
    play19.load = lazy25.policy
    os.environ["FULL"] = "1"
    model = bench.agent()
    os.environ.pop("FULL")
    os.environ.pop("FAST", None)
    checks = {v: Counter() for v in ["aisle25"] + variants}
    tables = {v: [] for v in variants}
    start = time.perf_counter()
    for j in selected:
        for pool in pools.split(","):
            if free_virtual() < 2048:
                clean()
                resource25.wait()
            a, others = load_board(j, pool, n, model, variants, verify, checks)
            for b in others:
                rows = compare(a, b, pool)
                tables[b["var"]].extend(rows)
                print(
                    j,
                    pool,
                    b["var"],
                    a["scores"],
                    b["scores"],
                    [r["first_change"] for r in rows],
                    round(time.perf_counter() - start, 1),
                    mem(),
                    flush=True,
                )
            if mem()[-1] > 430:
                clean()
        clean()
    for var, rows in tables.items():
        summary = report(rows, "aisle25", var, pools)
        summary.update(
            verified={k: checks[k] for k in ("aisle25", var)},
            sha256=audit25.digest(D / (var.partition("-")[0] + ".py")),
        )
        stamp = maps.replace(":", "_").replace(",", "_") + "-" + pools.replace(",", "_")
        (repo / f"{stamp}-{var}.json").write_text(
            json.dumps(summary, indent=1), encoding="utf8"
        )
        print(var, summary["total"], flush=True)
        for key in ("family", "pool"):
            for name, s in summary["groups"][key].items():
                print(name, s["orders"], s["win_draw_loss"], s["zeroes"], flush=True)


if __name__ == "__main__":
    main()
