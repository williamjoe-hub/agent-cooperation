"""Deterministic, cache-friendly planning kernels. No learned parameters or history."""
from lab24 import *
def replace(s,x,y,n=1):
    assert s.count(x)==n,(x,s.count(x))
    return s.replace(x,y)
def robust(s):
    start=s.index('    s, q, h, v, timers, items = z')
    end=s.index('    d = k.dist',start)
    s=s[:start]+'''    s, q = z[i], z[1-i]
    target = goal24(k, s, z[i+2], z[3-i] == 5, z[4], z[5], mode)
    if target is None:
        return 4
    a = k.first[target][s]
    if a < 4 and k.moves[s][a] // 4 == q // 4:
        b = k.detour(s, q // 4, target)
        return b if b >= 0 else 4
    return a


@lru_cache(49152)
def goal24(k, s, h, peer_plate, timers, items, mode):
    """The target depends only on the current cook, order state and plate commitment."""
'''+s[end:]
    start=s.index('    if not choices:\n        return 4')
    end=s.index('class Planner(Cross)',start)
    s=s[:start]+'''    return min(choices)[2] if choices else None


'''+s[end:]
    s=s.replace('v != 5 and','not peer_plate and')
    s=replace(s,'@lru_cache(98304)','@lru_cache(49152)')
    s=replace(s,'    @lru_cache(24576)\n    def walk(k, i, style, stage, state, g, limit):','''    def walk(k, i, style, stage, state, g, limit):
        if limit >= 22:
            return Planner.segment24(k,i,style,stage,state,g,limit)[:3]
        end, score, seq, hits = Planner.segment24(k, i, style, stage, state, g, 22)
        if len(seq) <= limit:
            return end, score, seq
        return seq[limit][0], sum(h < limit for h in hits), seq[:limit]

    @staticmethod
    @lru_cache(24576)
    def segment24(k, i, style, stage, state, g, limit):''')
    s=replace(s,'        path = []\n        count = 0','        path = []\n        hits = []\n        count = 0')
    s=replace(s,'            count += r\n            changed','            count += r\n            if r: hits.extend([t]*r)\n            changed')
    s=replace(s,'        return state, count, path','        return state, count, path, hits')
    return s

def cross(s):
    a=s.index('@lru_cache(65536)\ndef potential(')
    b=s.index('@lru_cache(maxsize=128)',a)
    s=s[:a]+'''def potential(state):
    return point24(state[4], state[2], state[3], min(3, len(state[5])))


@lru_cache(24576)
def point24(timers, a, b, count):
    return sum(VALUES[t] for t in timers) + HAND[a] + HAND[b] + .02 * count


'''+s[b:]
    a=s.index('    def search(self, state, remaining):')
    b=s.index('@lru_cache(maxsize=4096)',a)
    s=s[:a]+'''    def search(self, state, remaining):
        # Only the first twenty controls are consumed before the next replanning pass.
        horizon = min(self.horizon, remaining)
        k, i = self.k, self.role
        buckets = [{} for _ in range(horizon+1)]
        buckets[0][state] = (0,0,[],0.0,0)
        history_best = {}
        value = -9999
        result = ()
        terminal = self.terminal if remaining > horizon else .15
        width, style, stage = self.beam, self.style, self.stage
        pref, cost, walk = self.preference, self.cost, self.walk
        def order(x):
            return -x[1][0]
        for d, bucket in enumerate(buckets):
            if not bucket:
                continue
            for old, (_, orders, history, bonus, depth) in sorted(bucket.items(),key=order)[:width]:
                base = potential(old)
                limit = min(22,horizon-depth)
                for new, served, more in expand(walk, k, i, style, stage, old, limit):
                    length = depth + len(more)
                    count = orders + served
                    if length < horizon and history_best.get((new, count), 999) <= length:
                        continue
                    pot = potential(new)
                    extra = bonus + (horizon - length) * pref * (served + pot - base)
                    if length >= horizon:
                        score = count + pot * terminal + extra
                        if score > value:
                            value = score
                            result = history if depth >= 20 else history + more
                        continue
                    history_best[new,count] = length
                    target = buckets[max(d+1, length//6)]
                    score = count + pot + extra - cost*length
                    if new not in target or score > target[new][0]:
                        prefix = history if depth >= 20 else history + more
                        target[new] = (score,count,prefix,extra,length)
        return tuple(result[:20])


'''+s[b:]
    return s
def patch(which,out):
    p=R/which
    q=R/out
    q.mkdir(exist_ok=True,parents=True)
    for key,fn in (('robust',robust),('cross',cross)):
        old=p/(key+'.py');new=q/old.name
        text=fn(old.read_text(encoding='utf8'))
        compile(text,str(new),'exec')
        new.write_text(text,encoding='utf8')
if __name__=='__main__':
    patch('base','build/pace')

