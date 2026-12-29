"""Refactor baseline schedule search for interrupted geometry-only continuations."""
from setup26 import *
dst=WORK/'speed'
def carry():
    data=(BASE/'supply25.py').read_text()
    data=data.replace('schedule at the actual state on tick 12 before changing any action.','schedule at the actual state before changing any action.')
    data=data.replace('''@lru_cache(8)
def search(k, n, cap):
    feed, h, cuts, split = 0, 400, 5, 0.60
    width, mode = (48, 4) if cap == 2 else (120, 0)''','''def _schedule(k, n, cap, stages=1):
    feed, h, cuts, split = 0, 400, 5, 0.60
    width, mode = (48, 4) if cap == 2 else (120, 0)
    if stages > 1:
        cuts, split = 6, 0.55
        width, mode = (80 if cap == 2 else 384), 4
    stride = (8 * n + stages - 1) // stages''')
    data=data.replace('''    for depth in range(8 * n):
        pool = {}''','''    for depth in range(8 * n):
        if depth and depth % stride == 0:
            yield
        pool = {}''')
    idx=data.index('def realize(')
    data=data[:idx]+'''class SupplyPlan:
    """Resume the board-only search at deterministic layer boundaries."""

    def __init__(self, k, n, cap, stages):
        self.source = _schedule(k, n, cap, stages)
        self.done = 0
        self.jobs = ()

    def until(self, stage):
        while self.source is not None and self.done < stage:
            self.done += 1
            try:
                next(self.source)
            except StopIteration as stop:
                self.jobs = stop.value
                self.source = None
        return self.jobs


@lru_cache(8)
def search(k, n, cap):
    return SupplyPlan(k, n, cap, 1).until(1)


@lru_cache(32)
def wider(k, n, cap):
    return SupplyPlan(k, n, cap, 7 if cap == 2 else (5 if n <= 12 else 9))


'''+data[idx:]
    data=data.replace('''                    self.transport = (z, goal)
        if t in (4, 8, 12)''','''                    self.transport = self.refill = (z, goal)
        if t in (3, 5, 6, 7, 9, 10, 11) and getattr(self, "refill", None):
            _, goal = self.refill
            stage = t - 2 - (t > 4) - (t > 8)
            wider(self.k, goal, 2).until(stage)
        if t in (4, 8, 12)''')
    data=data.replace('''                self.transport = None
        return super().pair(obs)''','''                self.transport = None
        if 12 <= t <= 21 and getattr(self, "refill", None):
            initial, goal = self.refill
            if t == 12:
                current = encode(self.k, obs)
                before = realized(self.k, current, self.actions[t:], 400 - t, self.option)
                if before >= goal:
                    self.refill = None
                jobs = wider(self.k, goal, 2).until(7)
            else:
                jobs = wider(self.k, goal, 3).until(t - 12)
            due = 17 if goal <= 12 else 21
            if self.refill and t in (12, due):
                if jobs:
                    current = encode(self.k, obs)
                    new = join(self.k, current, self.actions[t:], initial, jobs, 400 - t, goal)
                    if new:
                        self.actions = self.actions[:t] + new
                        self.refill = None
                if t == due:
                    self.refill = None
        return super().pair(obs)''')
    assert 'yield\n        pool' in data
    (dst/'supply25.py').write_text(data,encoding='utf8')
if __name__=='__main__':carry()


