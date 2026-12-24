"""Diagnostic only: compare three alternatives on pre-recorded multiroom conditions."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import argparse
import submission
from submission import Controller, Kitchen
from evaluate import LOG, read_json, write_json, rollout


class TestKitchen(Kitchen):
    def __init__(self, grid):
        super().__init__(grid)
        floor = self.floor
        delta = (-self.w, self.w, 1, -1)
        self.near = {p: [p + k for k in delta if p + k in floor] for p in floor}
        self.blind = set()
        self.lanes = set()
        if not self.ring:
            seen = set()
            for p in floor:
                if p in seen or len(self.near[p]) > 2:
                    continue
                strand = [p]
                seen.add(p)
                for c in strand:
                    for t in self.near[c]:
                        if t not in seen and len(self.near[t]) <= 2:
                            seen.add(t)
                            strand.append(t)
                if len(strand) >= 3:
                    self.lanes.update(strand)
                    if any(len(self.near[c]) == 1 for c in strand):
                        self.blind.update(strand)


class TestController(Controller):
    trigger = 0

    def __init__(self, *args):
        super().__init__(*args)
        self.close = 0
        self.escape = [[], []]
        self.cooldown = 0

    def pair(self, obs):
        previous = self.last_inv
        import sys

        def capture(frame, event, arg):
            if frame.f_code is Controller.pair.__code__ and event == "return":
                self.goals = frame.f_locals["goals"]

        old = sys.getprofile()
        sys.setprofile(capture)
        try:
            a = super().pair(obs)
        finally:
            sys.setprofile(old)
        k = self.k
        if self.trigger == 20 and self.last_inv != previous:
            self.close = 0
        if self.avoid and k.lanes and self.mismatch and not k.bridge:
            pos = [
                4 * (p["position"][1] * k.w + p["position"][0]) + p["direction"]
                for p in obs["players"]
            ]
            self.traffic(pos, a, self.goals)
            self.expected = [k.moves[s][m] for s, m in zip(pos, a)]
        return a

    def traffic(self, pos, a, goals):
        k = self.k
        x, y = [s // 4 for s in pos]
        self.close = (
            self.close + 1 if y in k.near[x] or set(k.near[x]).intersection(k.near[y]) else 0
        )
        if self.close >= self.trigger:
            self.cooldown = 35
        else:
            self.cooldown = max(0, self.cooldown - 1)
        if not self.cooldown:
            return
        for i, s in enumerate(pos):
            p, b = s // 4, pos[1 - i] // 4
            g = goals[i]
            if a[i] == 5:
                self.escape[i] = []
                continue
            if self.escape[i]:
                a[i] = self.escape[i].pop(0)
                continue
            if g is None:
                continue
            dest = k.moves[s][a[i]] // 4
            if dest in k.blind and p not in k.blind:
                alt = k.detour(s, dest, g)
                if alt >= 0:
                    a[i] = alt
                    continue
            if self.close < 2 or (p not in k.lanes and b not in k.lanes):
                continue
            if k.detour(s, b, g) >= 0 and p not in k.lanes:
                continue
            paths = deque([(s, [])])
            seen = {b, p}
            while paths:
                u, path = paths.popleft()
                if len(k.near[u // 4]) >= 3:
                    exits = [
                        (t // 4 in k.blind, -len(k.near[t // 4]), m)
                        for m, t in enumerate(k.moves[u][:4])
                        if t // 4 not in seen
                    ]
                    if exits:
                        path.append(min(exits)[-1])
                        path.extend([4, 4])
                        a[i] = path[0]
                        self.escape[i] = path[1:]
                    break
                for m, t in enumerate(k.moves[u][:4]):
                    if t // 4 not in seen:
                        seen.add(t // 4)
                        paths.append((t, path + [m]))


def trial(info):
    from arena.engine import Engine

    spec, rows = info
    submission.Kitchen = TestKitchen
    submission.Controller = TestController
    engine = Engine(spec)
    result = []
    for trigger in [0, 9, 20]:
        TestController.trigger = trigger
        test = [dict(r, trigger=trigger) for r in rows]
        rollout(engine, test)
        result.extend(test)
    print(spec["id"], flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    tasks = []
    for suite in ["final", "holdout"]:
        data = read_json(LOG / (suite + ".json"))
        for m in data["maps"]:
            if m["family"] == "multiroom":
                tasks.append(
                    (m, [r for r in data["rows"] if r["policy"] == "final" and r["map"] == m["id"]])
                )
    with ProcessPoolExecutor(p.parse_args().workers) as pool:
        results = [r for block in pool.map(trial, tasks) for r in block]
    write_json(LOG / "traffic.json", dict(rows=results))


if __name__ == "__main__":
    main()
