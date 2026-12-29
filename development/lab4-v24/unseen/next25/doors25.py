"""Developmental screening for rare passage actions. Evaluate both actors after any trigger."""

if __name__ == "__main__":
    import resource25

    resource25.wait()
from paired25 import *
from safebench25 import clean, destination
import accelerated25 as fast
import audit25
from collections import Counter


def opportunities(k, tr, i, owner):
    history = owner.History()
    active = True
    found = None
    for t, row in enumerate(tr):
        if active:
            active = bool(row[9])
            continue
        action = owner.attempt(k, row[:6], i, history, 400 - t)
        if action is not None:
            return dict(
                time=t,
                old=row[6],
                advice=action,
                hand=row[2 + i],
                peer=row[3 - i],
                tiles=[row[i] // 4, row[1 - i] // 4],
            )
        history.a = row[6]
    return found


def sample(split):
    if split == "devbc":
        for j in range(32):
            ref = ("united24", "detour25-0", "united24", "lane25-3")[j % 4]
            for t in range((4, 5, 1, 3)[j % 4]):
                yield j, ("alt" + str(t) if t else "bc"), ref, "development"
        return
    if split == "dev":
        for j in range(3, 32, 4):
            for group in ("bc", "alt1", "alt2"):
                yield j, group, "lane25-3", "initial"
        for j in range(131, 176, 4):
            yield j, "bc", "aisle25", "extra"
        for j in range(2, 32, 4):
            yield j, "bc", "united24", "bottleneck"
        for j in (138, 162, 174):
            for group in ("bc", "alt1"):
                yield j, group, "united24", "bottleneck"
        return
    if split == "early":
        for j in range(34, 64):
            if j % 4 not in (2, 3):
                continue
            for pool in ("test", "rule"):
                yield j, pool, "lane25-3" if j % 4 == 3 else "united24", "early"
        return
    if split == "actor":
        for j in (2, 3, 6, 7):
            yield j, "adjusted", "united24", "actor"
        return
    raise ValueError(split)


def main():
    split, raw = sys.argv[1:3]
    variants = raw.split(",")
    watch = "verify" in sys.argv[3:]
    forecast = "only" in sys.argv[3:]
    tables = {v: [] for v in variants}
    counts = {v: Counter() for v in variants}
    machine = bench.agent()
    bench.install = fast.install
    bench.Episode.__init__ = fast.init
    bench.Agent.act_batch = fast.act
    bench.trial = destination
    os.environ.pop("FAST", None)
    os.environ["SCREEN"] = "1"
    folder = D / "doors"
    folder.mkdir(exist_ok=True)
    start = time.perf_counter()
    for j, pool, ref, src in sample(split):
        who = name_for(j, pool)
        if split == "actor" and j % 4 == 3:
            os.environ["REFERENCE"] = "united24"
            ref = "aisle25"
            init = bench.run(machine, j, who, 2, ref)
        else:
            init = load(j, who, 2, ref)
        k = core.kitchen(initial(init["m"], 0))
        for var in variants:
            if free_virtual() < 2048:
                clean()
                resource25.wait()
            module, _, mode = var.partition("-")
            owner = importlib.import_module(module)
            owner.MODE = int(mode or 0)
            hits = [
                opportunities(k, tr, u // 2, owner)
                for u, tr in enumerate(init["traces"])
            ]
            n = sum(x is not None for x in hits)
            if n and not forecast:
                os.environ["REFERENCE"] = ref
                new = bench.run(machine, j, who, 2, var)
                if watch:
                    counts[var].update(audit25.verify(new))
            else:
                new = init
            rows = compare(init, new, pool)
            for row, proposal in zip(rows, hits):
                row.update(source=src, proposal=proposal)
                if not proposal:
                    assert row["first_change"] is None
                elif row["first_change"] is not None:
                    assert row["first_change"] >= proposal["time"]
            tables[var].extend(rows)
            if n:
                print(
                    "probe",
                    j,
                    who,
                    var,
                    n,
                    init["scores"],
                    new["scores"],
                    mem()[-1],
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
            if mem()[-1] > 400:
                clean()
        clean()
    for var, rows in tables.items():
        rep = report(rows, "aisle25", var, split)
        rep["groups"]["source"] = {
            s: score([r for r in rows if r["source"] == s])
            for s in sorted({r["source"] for r in rows})
        }
        active = [c for c in rows if c["proposal"] is not None]
        touches = Counter(
            f"{c['proposal']['hand']}/{c['proposal']['peer']}" for c in active
        )

        def pair(s):
            return s["orders"][1] - s["orders"][0]

        rep.update(
            source=split,
            affected=len(active),
            hands=dict(touches),
            verified=counts[var],
            proposal_only=forecast,
        )
        target = folder / f"{split}-{var}{'-forecast' if forecast else ''}.json"
        target.write_text(json.dumps(rep, indent=1), encoding="utf8")
        print(
            var,
            rep["total"]["orders"],
            rep["total"]["win_draw_loss"],
            len(active),
            dict(touches),
            {s: pair(t) for s, t in rep["groups"]["source"].items()},
            flush=True,
        )


if __name__ == "__main__":
    main()
