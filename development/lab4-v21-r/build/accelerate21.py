"""Exact path prefix reuse test. Does not change the frozen archive."""
from lab21 import *
def make():
    target=D/'perf'
    target.mkdir(exist_ok=True)
    s=(R/'src/cross.py').read_text(encoding='utf8')
    s=s.replace('def potential(state):','@lru_cache(65536)\ndef potential(state):')
    block=s[s.index('    @staticmethod\n    @lru_cache(24576)\n    def walk'):s.index('    def search(')]
    s=s.replace(block,'''    @staticmethod
    def walk(k, i, style, stage, state, g, limit):
        # Horizon affects the stopping point only. Reuse a long path and
        # count deliveries strictly before the truncated endpoint.
        end, score, seq, hits = Cross.expansion(k, i, style, stage, state, g, max(22,limit))
        if len(seq) <= limit:
            return end, score, seq
        earned = sum(x < limit for x in hits) if hits else 0
        return seq[limit][0], earned, seq[:limit]

'''+block.replace('def walk(','def expansion(').replace('        total = 0','        total = 0\n        hits = []').replace('            total += r','            if r:\n                total += r\n                hits += [t] * r').replace('return state, total, path','return state, total, path, hits'))
    s=s.replace('''                base = potential(old)
                for g in self.goals(old) or [None]:
                    limit = horizon - len(history)
                    new, served, more = self.walk(
                        k, i, self.style, self.stage, old, g, min(limit, 22)
                    )
                    length = len(history) + len(more)
                    count = orders + served
                    pot = potential(new)''','''                base = potential(old)
                depth = len(history)
                limit = min(22, horizon-depth)
                for new, served, more in expand(self.walk, k, i, self.style, self.stage, old, limit):
                    length = depth + len(more)
                    count = orders + served
                    if length < horizon and history_best.get((new, count), 999) <= length:
                        continue
                    pot = potential(new)''')
    s=s.replace('''                    if history_best.get((new, count), 999) <= length:
                        continue
                    history_best''','''                    history_best''')
    assert 'in expand(self.walk' in s
    s+='''
@lru_cache(12288)
def expand(walk,k,i,style,stage,old,limit):
    return tuple(walk(k,i,style,stage,old,g,limit) for g in (Cross.options17(k,i,stage,old) or (None,)))
'''
    (target/'cross.py').write_bytes(s.encode())
if __name__=='__main__':make()

