"""Compare frequencies of compatible transitions under two locally trained policy ensembles."""

from functools import lru_cache
import numpy as np
from dynamics import step


@lru_cache(2)
def read_pan(path):
    with np.load(path, allow_pickle=False) as z:
        return tuple(z[e] for e in "AaBbCc")


def probabilities(bank, z, i):
    A, a, B, b, C, c = bank
    s = z[1 - i]
    q = z[i]
    v = s // 4 * 26
    u = q // 4 * 26
    p = a + A[v] + A[u + 1] + A[v + 2 + s % 4] + A[u + 6 + q % 4]
    for x, h in ((v, z[3 - i]), (u, z[2 + i])):
        if h == 3:
            p += A[x + 23]
        if h == 5:
            p += A[x + 22]
        if h == 9:
            p += 3 * A[x + 18] + A[x + 21]
    for k, h in zip((6, 32), z[4]):
        x = k * 26
        if h > 20:
            p += (23 - h) * A[x + 16]
        elif h == 20:
            p += 3 * A[x + 16]
        else:
            p += 3 * A[x + 18] + h * A[x + 20]
            if not h:
                p += A[x + 21]
    for k, h in z[5]:
        x = k * 26
        p -= A[x + 11]
        if h == 9:
            p += 3 * A[x + 18] + A[x + 21]
        else:
            p += A[x + 22 + (h == 3)]
    r = np.tanh(np.tanh(p)[:, None, :] @ B + b)
    y = (r @ C + c)[:, 0]
    f = np.exp(y - y.max(1, keepdims=True))
    return f / f.sum(1, keepdims=True)


class Pan:
    def __init__(self, bank):
        self.bank = bank
        n = len(bank[1])
        self.s = np.zeros(n)
        self.m = np.zeros(2)
        self.t = np.zeros(2)
        self.r = np.zeros(2)
        self.c = 0
        self.f = 0

    def add(self, k, x, z, i, a):
        j = 1 - i
        if x[2 + j] != z[2 + j]:
            possible = [5]
        elif x[j] != z[j]:
            possible = [z[j] % 4]
        else:
            possible = [u for u in range(6) if step(k, x, *((u, a) if i else (a, u)))[0] == z]
            if not possible:
                return
        p = probabilities(self.bank, x, i)
        w = p[:, possible].sum(1)
        w = w * 0.955 + len(possible) * 0.0075
        self.s += np.log(w)
        m = w.reshape(2, -1).mean(1)
        self.m += np.log(m)
        self.r = self.r * 0.92 + np.log(m)
        self.c += 1
        if abs(float(m[0] - m[1])) > 0.09:
            self.t += np.log(m)
            self.f += 1

    def summary(self):
        n = max(1, self.c)
        best = self.s.reshape(2, -1).max(1) / n
        mean = self.s.reshape(2, -1).mean(1) / n
        f = []
        for x in (self.m / n, best, mean, self.t / max(self.f, 1), self.r / min(11, n)):
            f.extend((x[0], x[1], x[0] - x[1], x[0] > x[1]))
        f.append(self.f / n)
        return f
