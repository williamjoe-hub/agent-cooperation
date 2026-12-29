"""Run optional equivalent solver variants in separate fresh processes."""

if __name__ == "__main__":
    import resource25

    resource25.wait()
from pathlib import Path
import sys, json

D = Path(__file__).resolve().parent
target = D / "compact"


def main():
    task = sys.argv.pop(1)
    if task == "time":
        import expense25 as ex

        sys.path.insert(0, str(target))
        import duplex25, express25, rapid25

        assert all(Path(m.__file__).parent == target for m in (express25, rapid25))
        ex.D = target
        duplex25.main()
        j, peer, roles = sys.argv[1:4]
        p = f"{j}-{peer}-{roles}.json"
        sample = json.loads((target / "duplex" / p).read_bytes())
        control = json.loads((D / "duplex" / f"{j}-{peer}-01.json").read_bytes())
        for row in sample["groups"]:
            before = control["groups"][row["role"]]
            duplex25.compare(row, before)
        stats = {}
        for m in (express25, rapid25):
            stats[m.__name__] = dict(
                solve=m.solve.cache_info()._asdict(),
                graphs=[
                    dict(
                        role=g.i,
                        style=g.style,
                        stage=g.stage,
                        states=len(g.z),
                        expansions=g.expansions,
                    )
                    for g in m._GRAPHS.values()
                ],
            )
        print(stats, flush=True)
        sample.update(verified=True, stats=stats)
        (target / "duplex" / p).write_text(
            json.dumps(sample, indent=1), encoding="utf8"
        )
        return
    if task == "cross":
        import checkspeed25 as check

        name = "express25"
    elif task == "robust":
        import checkrapid25 as check

        name = "rapid25"
    else:
        raise ValueError(task)
    sys.path.insert(0, str(target))
    import express25, rapid25

    assert all(Path(m.__file__).parent == target for m in (express25, rapid25))
    check.D = target
    sys.argv.insert(1, name)
    check.main()


if __name__ == "__main__":
    main()
