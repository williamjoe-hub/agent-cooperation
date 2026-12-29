"""Paired trial on newly generated eligible ring and bottleneck maps only.
Run python -E -B build/adapt6/guard2.py from the root. 8 episodes for each partner per layout.
"""

from test import (
    HERE,
    R,
    actors,
    generate,
    initial,
    kitchen,
    step,
    encode,
    decode,
    ProcessPoolExecutor,
    mean,
    json,
    time,
    hashlib,
)
import responder
from context_policy import narrow_route, threshold, COORDINATED

MODES = ("v6", "off", "guard")
SEEDS = (89440, 89441, 89442, 89443)
OFFSET = 8354100


def guard(actor, z, remaining):
    alt = actor.generic
    if alt.mode >= COORDINATED or alt.n < 16 or alt.error <= threshold(actor.k):
        return None
    i = actor.i
    w = actor.k.w
    x, y = z[i] // 4, z[1 - i] // 4
    distance = abs(x // w - y // w) + abs(x % w - y % w)
    if alt.repeats >= 1 or (distance <= 2 and alt.wait >= 1):
        actor.guard_until = remaining - 5
    if remaining <= getattr(actor, "guard_until", 400):
        return None
    return narrow_route(actor, z, remaining)


def simulate(job):
    idx, spec, style, first = job
    agent, mate = actors(style)
    rows = []
    for j in range(first, first + 4):
        seed = OFFSET + idx * 1000 + j
        role = j % 2
        out = {}
        for mode in MODES:
            opts = {"v6": narrow_route, "off": lambda *args: None, "guard": guard}
            calls = 0

            def wrap(actor, z, remaining):
                nonlocal calls
                action = opts[mode](actor, z, remaining)
                calls += int(action is not None)
                return action

            responder.narrow_route = wrap
            obs = initial(spec, seed)
            if j // 2 % 2:
                obs["players"].reverse()
            k = kitchen(obs)
            z = encode(k, obs)
            agent.reset([seed + 100], role)
            mate.reset([seed + 200], 1 - role)
            orders = collisions = 0
            for t in range(400):
                a = agent.act_batch([obs])[0]
                b = mate.act_batch([obs])[0]
                u, r = step(k, z, *((b, a) if role else (a, b)))
                collisions += int(a < 4 and k.moves[z[role]][a] // 4 != u[role] // 4)
                orders += r
                z = u
                obs = decode(k, z, t + 1)
            out[mode] = dict(orders=orders, collisions=collisions, calls=calls)
        rows.append(
            dict(
                map=spec["id"],
                family=spec["family"],
                seed=seed,
                role=role,
                partner=style,
                results=out,
            )
        )
    print(
        spec["id"],
        style,
        first,
        *(sum(r["results"][m]["orders"] for r in rows) for m in MODES),
        flush=True,
    )
    return rows


def summary(rows):
    return {
        m: dict(
            average=mean(x["results"][m]["orders"] for x in rows),
            net=sum(
                x["results"][m]["orders"] - x["results"]["v6"]["orders"] for x in rows
            ),
            wins=sum(
                x["results"][m]["orders"] > x["results"]["v6"]["orders"] for x in rows
            ),
            losses=sum(
                x["results"][m]["orders"] < x["results"]["v6"]["orders"] for x in rows
            ),
            zero=sum(x["results"][m]["orders"] == 0 for x in rows),
            calls=sum(x["results"][m]["calls"] for x in rows),
            collisions=sum(x["results"][m]["collisions"] for x in rows),
        )
        for m in MODES
    }


def main():
    begin = time.perf_counter()
    layouts = [generate(f, seed) for seed in SEEDS for f in ("ring", "bottleneck")]
    assert all(threshold(kitchen(initial(s, 0))) < 1 for s in layouts)
    assert len({tuple(s["grid"]) for s in layouts}) == 8
    jobs = [
        (i, s, sty, start)
        for start in (0, 4)
        for sty in ("team", "neural")
        for i, s in enumerate(layouts)
    ]
    with ProcessPoolExecutor(8) as p:
        rows = sum(p.map(simulate, jobs), [])
    assert (
        len(rows) == 128
        and len({(r["map"], r["seed"], r["partner"]) for r in rows}) == 128
    )
    panels = {"all": summary(rows)}
    for field in ("family", "partner", "role", "map"):
        for label in sorted(set(r[field] for r in rows)):
            panels[str(label)] = summary([r for r in rows if r[field] == label])
    manifest = dict(
        line.split()
        for line in (R / "logs/manifest.txt")
        .read_text(encoding="utf-8-sig")
        .splitlines()
    )
    sha = manifest.pop("oj.zip")
    assert all(
        hashlib.sha256((R / "src" / name).read_bytes()).hexdigest() == value
        for name, value in manifest.items()
    )
    out = dict(
        seeds=SEEDS,
        offset=OFFSET,
        layouts=layouts,
        archive_sha256=sha,
        results=rows,
        panels=panels,
        seconds=time.perf_counter() - begin,
    )
    (HERE / "guard2.json").write_text(json.dumps(out, separators=(",", ":")))
    for k, v in panels.items():
        print(
            k,
            *(round(v[m]["average"], 4) for m in MODES),
            v["off"]["net"],
            v["guard"]["net"],
        )
    print(out["seconds"])


if __name__ == "__main__":
    main()


def combined():
    data = [json.loads((HERE / f).read_bytes()) for f in ("guard.json", "guard2.json")]
    assert len({s["archive_sha256"] for s in data}) == 1
    assert len({tuple(x["grid"]) for s in data for x in s["layouts"]}) == 16
    rows = [r for s in data for r in s["results"]]
    assert len(rows) == 256 == len({(r["partner"], r["seed"]) for r in rows})
    print("Combined comparison, 256 matched sets")
    print(
        "group n mode mean orders wins_vs_v6 ties losses_vs_v6 net_vs_v6 zero blocked_moves calls"
    )

    def report(name, panel):
        for k, v in summary(panel).items():
            print(
                name,
                len(panel),
                k,
                round(v["average"], 6),
                sum(r["results"][k]["orders"] for r in panel),
                v["wins"],
                len(panel) - v["wins"] - v["losses"],
                v["losses"],
                v["net"],
                v["zero"],
                v["collisions"],
                v["calls"],
            )

    report("all", rows)
    for field in ("partner", "family", "role"):
        for value in sorted({r[field] for r in rows}):
            report(value, [r for r in rows if r[field] == value])


if __name__ == "__main__" and (HERE / "guard.json").exists():
    combined()
