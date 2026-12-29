"""Summaries of currently visible moves for distinguishing short-horizon role preferences."""


def extra(r, s):
    n = max(1, r.fit.n)
    p = s.prob
    v = [x / n for x in r.fit.cum]
    first, best = max(v[:3]), max(v[3:])
    diff = first - best
    return [
        first,
        best,
        diff,
        min(v[3:]),
        max(v[3:]) - min(v[3:]),
        sum(p[:3]),
        sum(p[3:6]),
        max(p[:3]),
        max(p[3:6]),
        *(p[3:]),
        *v,
        *(q - best for q in v[3:]),
        *(w / n for w in s.loss),
        *(w / n for w in s.lp),
        r.delay / n,
        r.drought / n,
        r.same / n,
        s.hold / n,
        s.quiet / n,
        r.delay >= 4,
        s.frozen >= 3,
        s.clash >= 1,
    ]
