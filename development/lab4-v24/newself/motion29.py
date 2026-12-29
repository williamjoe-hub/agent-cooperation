"""Enumerate exact simultaneous motion between interactions on a connected map."""
from functools import lru_cache
import numpy as np


def bits(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length() - 1
        mask -= b


class Motion:
    def __init__(self, k, shelves=()):
        self.k = k
        sites = k.onions + k.plates + k.goals + k.pots + tuple(shelves)
        faces = [s for c in sites for s, d in k.dist[c].items() if d == 1]
        actual = {s:i for i,s in enumerate(faces)}
        self.site = [j for j,c in enumerate(sites) for s, d in k.dist[c].items() if d == 1]
        self.at = tuple(tuple(i for i,c in enumerate(self.site) if c == r) for r in range(len(sites)))
        cells = tuple(sorted(k.floor))
        self.n = nf = len(faces)
        poses = faces.copy()
        self.ix = ix = {}
        for p in cells:
            low = 4 * p
            anon = next((s for s in range(low, low + 4) if s not in actual), None)
            if anon is not None:
                poses.append(anon)
            for s in range(low, low + 4):
                ix[s] = actual.get(s, len(poses) - 1)
        self.poses = tuple(poses)
        self.cell = cell = [s // 4 for s in poses]
        P = self.P = len(poses)
        assert P <= 64
        self.moves = move = []
        for s in poses:
            acts = {}
            for a in (4, 0, 1, 2, 3):
                acts.setdefault(ix[k.moves[s][a]], a)
            move.append(tuple(acts.items()))
        self.pairs = pairs = [(i,j) for i in range(P) for j in range(P) if cell[i] != cell[j]]
        rows = self.rows = [[-1] * P for i in range(P)]
        for i,(a,b) in enumerate(pairs):
            rows[a][b] = i
        self.succ = succ = []
        nxt, ptr = [], []
        for i,j in pairs:
            ptr.append(len(nxt))
            edges = tuple((rows[x][y],a,b) for x,a in move[i] for y,b in move[j]
                          if cell[x] != cell[y] and (cell[x] != cell[j] or cell[y] != cell[i]))
            nxt.extend(e[0] for e in edges)
            succ.append(edges)
        self.step = step = []
        for fixed in range(nf):
            step.append(tuple(sum(1 << y for y,a in move[i] if cell[y] != cell[fixed]) for i in range(P)))
        self.shift = lru_cache(32768)(self._shift)
        self.addr = lru_cache(16384)(self._addr)
        self.rev = rev = np.asarray([rows[j][i] for i,j in pairs], dtype=np.int32)
        a = np.zeros((len(pairs), nf), dtype=np.uint64)
        for i, (x,y) in enumerate(pairs):
            if x < nf:
                a[i,x] = 1 << y
        ptr = np.asarray(ptr)
        nxt = np.asarray(nxt)
        tab = [a]
        for _ in range(40):
            b = np.bitwise_or.reduceat(a[nxt], ptr, axis=0)
            if np.array_equal(a, b):
                break
            tab.append(b)
            a = b
        self.R = np.stack(tab,axis=2)
        self.limit = len(tab) - 1
        self.find = lru_cache(32768)(self._find)

    def _shift(self, i, mask):
        arr = self.step[i]
        y = 0
        while mask:
            b = mask & -mask
            y |= arr[b.bit_length() - 1]
            mask -= b
        return y

    def _addr(self, x, mask):
        rows = self.rows[x]
        if mask & (mask-1):
            ix = [rows[y] for y in bits(mask)]
            seq = [np.bitwise_or.reduce(self.R[idx], axis=0) for idx in (ix, self.rev[ix])]
        else:
            i = rows[mask.bit_length()-1]
            seq = [self.R[i], self.R[self.rev[i]]]
        arr = np.concatenate(seq)
        return tuple((i, j.tolist()) for i,j in zip(map(int,arr.astype(bool).argmax(axis=1)),arr))

    def _find(self, x, mask, target, rest=0):
        t, row = self.addr(x,mask)[target]
        t = max(t, rest)
        pre = row[min(self.limit,t)]
        if not pre:
            return 1000, 0, 0
        return t+1, self.shift(target % self.n, pre), pre

    def extract(self, x, mask, target, d, peer, same):
        """Return the preceding peer pose and a compatible movement sequence."""
        y = target % self.n
        m = min(self.limit, d-1)
        for z in bits(mask):
            i = self.rows[x][z]
            a = int(self.R[i if target < self.n else self.rev[i],y,m])
            if same:
                if a >> peer & 1:
                    v, last = peer, 5
                    break
            else:
                v = next((u for u in bits(a) if self.step[y][u] >> peer & 1), None)
                if v is not None:
                    last = next(act for q,act in self.moves[v] if q == peer)
                    break
        else:
            raise AssertionError((x,mask,target,d,peer,same))
        initial = z
        seq = [(4,4)] * (d-1-m)
        for j in range(m-1, -1, -1):
            for p, a, b in self.succ[i]:
                if int(self.R[p if target < self.n else self.rev[p], y, j]) >> v & 1:
                    seq.append((a,b))
                    i = p
                    break
            else:
                raise AssertionError((i,target,v,j))
        seq.append((5,last) if target < self.n else (last,5))
        return initial, seq
