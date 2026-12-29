"""Split the cooker-exit search into exact, resumable heap prefixes."""
from setup26 import *
import makefast
out=WORK/'balanced'
out.mkdir(exist_ok=True)
def revised():
    text=(BASE/'replan14.py').read_text()
    text=text.replace('@lru_cache(1)\ndef graph(k,mode,cap):','def _builder(k,mode,cap):')
    text=text.replace('    while frontier and len(ids)<cap:\n        _,t,o,z=heappop(frontier)','''    while frontier and len(ids)<cap:
        if len(ids) in (2350, 4450, 6250, 8300):
            yield
        _,t,o,z=heappop(frontier)''')
    at=text.index('def propose(')
    text=text[:at]+'''class ExitSearch:
    """Finish the same stationary search, regardless of the number of warmup calls."""

    def __init__(self, k, mode, cap):
        self.steps = _builder(k, mode, cap)
        self.stage = 0
        self.result = None

    def advance(self, until):
        while self.result is None and self.stage < until:
            self.stage += 1
            try:
                next(self.steps)
            except StopIteration as stop:
                self.result = stop.value
                self.steps = None
        return self.result


@lru_cache(1)
def exit_search(k, mode, cap):
    return ExitSearch(k, mode, cap)


@lru_cache(1)
def graph(k, mode, cap):
    return exit_search(k, mode, cap).advance(5)


'''+text[at:]
    assert text.count('yield\n        _,t,o,z')==1
    (out/'replan14.py').write_text(text,encoding='utf8')
    txt=(WORK/'speed'/'cadence24.py').read_text()
    txt=txt.replace('    8: 57000,','    8: 53000,').replace('    9: 71000,','    9: 67000,').replace('    10: 84000,','    10: 79000,')
    txt=txt.replace('            plan = layout(self.k)\n            if t in EARLY:', '''            if t in (3, 4, 5, 7):
                from work13 import area
                if area(self.k) in (1, 3):
                    from replan14 import exit_search
                    exit_search(self.k, 4, 14400).advance(min(t - 2, 4))
            plan = layout(self.k)
            if t in EARLY:''')
    assert 'exit_search' in txt
    (out/'cadence24.py').write_text(txt,encoding='utf8')
    txt=(WORK/'speed'/'slope25.py').read_text()
    s=txt.index('def warm(net,stage):')
    e=txt.index('def forecast(',s)
    txt=txt[:s]+'''def warm(net, stage):
    if net.failed or net.ready:
        return
    limits = (44000, 120000, 204000, 296000, 389000, 482000, LIMIT, LIMIT)
    if net.cap < LIMIT:
        limits = (0, 0, 0, 72000, 160000, 254000, 360000, 360000)
    amount = limits[stage] - len(net.rank)
    if amount > 0 and not net.closed:
        net.expand(amount)
    if net.closed and not net.failed:
        if net.table is None:
            net.prepare()
        layers = (2, 4, 6, 8, 10, 12, 15, 31)[stage]
        if net.solved < layers:
            net.solve(layers - net.solved)


'''+txt[e:]
    (out/'slope25.py').write_text(txt,encoding='utf8')
    txt=(WORK/'speed'/'supply25.py').read_text()
    txt=txt.replace('''@lru_cache(32)
def wider(k, n, cap):
    return SupplyPlan(k, n, cap, 7 if cap == 2 else (5 if n <= 12 else 9))''','''@lru_cache(1)
def planning_room(k):
    return {}


def wider(k, n, cap):
    room = planning_room(k)
    if (n, cap) not in room:
        stages = 7 if cap == 2 else (5 if n <= 12 else 9)
        room[n, cap] = SupplyPlan(k, n, cap, stages)
    return room[n, cap]''')
    assert 'planning_room' in txt
    (out/'supply25.py').write_text(txt,encoding='utf8')
if __name__=='__main__':revised()

