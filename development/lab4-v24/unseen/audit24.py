"""Replay deterministic event expansions and schedule values against dynamics.step."""

from bench import FAMS, RULES, trial, read, initial, core, mem, purge, step
from cross import predict
import freight24 as f
import sys


def replay(k, z, i, sty, actions):
    total = 0
    for a in actions:
        b = predict(k, z, 1 - i, sty)
        z, r = step(k, z, *((b, a) if i else (a, b)))
        total += r
    return z, total


def check(j, var, n, part):
    d = read(trial(j, RULES[j % 3], n, var))
    k = core.kitchen(initial(d["m"], 0))
    arcs_seen = plans = 0
    if f.kind(k):
        for v, tr in enumerate(d["traces"]):
            i = v // n
            for row in tr[::part]:
                z = row[:6]
                for sty in range(3):
                    for end, r, moves, _ in f.expand(k, i, z, sty):
                        assert replay(k, z, i, sty, moves) == (end, r), (
                            j,
                            i,
                            sty,
                            z,
                            end,
                            moves,
                        )
                        arcs_seen += 1
    if f.kind(k) == 1:
        sty = j % 3
        for i in range(2):
            table = f.closure(k, i, sty, 1850, 0)
            if table is None:
                continue
            lookup, arcs, times, policy = table
            for z, idx in list(lookup.items())[:: max(1, len(lookup) // 15)]:
                for count, eta in enumerate(times[idx]):
                    if not count or eta > 400:
                        continue
                    moves = f.read_plan(arcs, policy, idx, count, 500)
                    assert moves and len(moves) == eta, (j, i, z, count, eta, moves)
                    assert replay(k, z, i, sty, moves)[1] >= count, (j, i, z, count, eta)
                    plans += 1
    return [arcs_seen, plans]


def main():
    begin, end = map(int, sys.argv[1].split(":"))
    total = [0, 0]
    for j in range(begin, end):
        arr = check(j, sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
        total = [x + y for x, y in zip(arr, total)]
        print(j, FAMS[j % 4], arr, mem(), flush=True)
        purge()
    print("deterministic arcs and plans verified", total)


if __name__ == "__main__":
    main()
