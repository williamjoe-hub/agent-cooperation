"""Build deterministic high-water-mark optimizations against the frozen V25 modules."""
from setup26 import *
dst=WORK/'speed'
dst.mkdir(exist_ok=True)
def cadence():
    data=(BASE/'cadence24.py').read_text()
    data=data.replace('from functools import lru_cache','from functools import lru_cache\nfrom array import array')
    data=data.replace('        self.pending = []\n','        self.pending = array("I")\n')
    data=data.replace('        self.offer = {}','        self.offer = []\n        self.order = array("i")')
    data=data.replace('                    self.offer[z] = -1e6','                    self.index[z] = len(self.offer)\n                    self.offer.append(-1e6)\n                    self.order.append(-1)')
    start=data.index('        offer, queue, states = self.offer')
    end=data.index('    def finish(self):',start)
    data=data[:start]+'''        offer, queue, states = self.offer, self.queue, self.states
        index, pending, ptr = self.index, self.pending, self.ptr
        order = self.order
        beta = self.beta
        edges = self.net.edges
        send = pending.append
        # Intern each discovered state once, regardless of how many incoming
        # edges refer to it. The heap still breaks every tie by the state itself.
        while queue and len(states) < limit:
            _, t, n, z = heappop(queue)
            parent = index[z]
            if order[parent] >= 0:
                continue
            order[parent] = len(states)
            states.append(z)
            ptr.append(len(pending))
            used = set()
            for child, d, r, flip in edges(z):
                if child in used:
                    continue
                used.add(child)
                j = index.get(child)
                if j is None:
                    j = index[child] = len(offer)
                    offer.append(1e6)
                    order.append(-1)
                if order[j] < 0:
                    tt, nn = t + d, n + r
                    rank = tt - beta * (nn + bias(child) / 27)
                    if rank < offer[j]:
                        offer[j] = rank
                        heappush(queue, (rank, tt, nn, child))
                send((j << 8) + (r << 7) + (flip << 6) + d)

    def connect(self):
        if self.queue is None:
            return
        self.advance(self.CAP)
        self.offer = self.queue = None
        self.ptr.append(len(self.pending))
        n = len(self.states)
        # Map provisional identifiers to the actual extraction order. Preserve
        # edge order when pruning states outside the final planning budget.
        order = np.frombuffer(self.order, dtype=np.int32)
        items = np.frombuffer(self.pending, dtype=np.uint32)
        targets = order[items >> 8]
        live = targets >= 0
        src = np.repeat(np.arange(n, dtype=np.int32), np.diff(self.ptr))[live]
        items = items[live]
        count = np.bincount(src, minlength=n).astype(np.int32)
        dead = count == 0
        count[dead] = 1
        ptr = np.cumsum(count, dtype=np.int32) - count
        rows = np.empty((int(count.sum()), 5), dtype=np.int32)
        active = np.ones(len(rows), dtype=np.bool_)
        active[ptr[dead]] = False
        rows[active, 0] = src
        rows[active, 1] = targets[live]
        rows[active, 2] = (items >> 7) & 1
        rows[active, 3] = items & 63
        rows[active, 4] = (items >> 6) & 1
        if np.any(dead):
            ids = np.flatnonzero(dead)
            rows[ptr[dead]] = np.array([0, 0, 0, 900, 0], dtype=np.int32)
            rows[ptr[dead], 0] = rows[ptr[dead], 1] = ids
        self.index = {z: i for i, z in enumerate(self.states)}
        self.pending = self.order = None
        self.ptr = ptr
        self.edges = rows

'''+data[end:]
    data=data.replace('    2: 0,\n    3: 6500,\n    4: 13500,\n    5: 22000,\n    6: 26500,\n    7: 38000,\n    8: 56000,\n    9: 69000,\n    10: 80500,','    2: 2500,\n    3: 9500,\n    4: 18500,\n    5: 27500,\n    6: 34000,\n    7: 43000,\n    8: 57000,\n    9: 71000,\n    10: 84000,')
    (dst/'cadence24.py').write_text(data,encoding='utf8')
def slope():
    data=(BASE/'slope25.py').read_text()
    data=data.replace('        if t<FIRST or not getattr(self,\'future\',None):\n            return super().pair(obs)', '''        if t < FIRST or not getattr(self, 'future', None):
            result = super().pair(obs)
            if 4 <= t <= 12 and getattr(self, 'future', None) and start(self.k) == 17:
                # Stagger the second graph before the first two graphs overlap.
                total = (2800, 7100, 9400, 12600, 15800, 18500, 21900, 25300, 34800)[t - 4]
                plan = second_layout(self.k)
                if plan is not None:
                    plan.advance(total)
            return result''')
    data=data.replace('amounts=(20000,46000,79000,-1)','amounts=(49000,67000,85500,-1)')
    (dst/'slope25.py').write_text(data,encoding='utf8')
if __name__=='__main__':
    cadence();slope()

