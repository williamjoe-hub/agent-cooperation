from pathlib import Path
f=Path('src/cross.py').read_text(encoding="utf-8-sig")
f=f.replace("class Cross:",'''EXPERIMENT = 1


class Cross:''')
f=f.replace("        self.style = 0","        self.style = 0\n        self.diff = EXPERIMENT")
f=f.replace('    def search(self, state, remaining):','''    def temporal(self, state, remaining):
        horizon=min(self.horizon, remaining)
        k,i = self.k, self.role
        slot = 6 if self.diff != 3 else 9
        buckets = [{} for _ in range(horizon + 1)]
        buckets[0][state] = (0,0,[],0.)
        history_best = {}
        value = -9999
        result = ()
        for d,bucket in enumerate(buckets):
            for old, (_,orders,history,bonus) in sorted(bucket.items(),key=lambda item:-item[1][0])[:self.beam]:
                base = potential(old)
                for g in self.goals(old) or [None]:
                    limit = horizon - len(history)
                    new, served, more = self.walk(k,i,self.style,self.stage,old,g,min(limit,22))
                    length = len(history) + len(more)
                    count = orders + served
                    pot = potential(new)
                    extra = bonus + (horizon - length)*self.preference*(served+pot-base)
                    if length >= horizon:
                        score = count + pot * (self.terminal if remaining > horizon else .15) + extra
                        if score>value:
                            value = score
                            result = history+more
                        continue
                    if history_best.get((new,count),999)<=length:continue
                    history_best[new,count] = length
                    target = buckets[max(d+1,length//slot)]
                    score = count + pot + extra - self.cost*length
                    if new not in target or score > target[new][0]:
                        target[new] = (score,count,history+more,extra)
        return tuple(result[:12])

    def search(self, state, remaining):
        if self.diff in (1,2,3): return self.temporal(state, remaining)''')
f=f.replace("choices += closest(k.onions + tuple(c for c, h in items if h == 3), 2)",'''if self.diff in (2,3,4):
                    choices += closest(k.onions)
                    viable = [c for c,h in items if h==3 and (k.bridge or
                              min(k.link[c,p] for p in k.pots)<min(dist[p].get(s,999) for p in k.pots)+1)]
                    choices += closest(viable,2)
                else:
                    choices += closest(k.onions + tuple(c for c, h in items if h == 3), 2)''')
f=f.replace('choices += closest([c for c in transfer(k) if c not in dict(items)], 2)','''if self.diff in (2,3,4):
                    choices += closest([c for c in transfer(k) if c not in dict(items) and
                                     min(dist[p][s] for p in k.pots)>min(k.link[c,p] for p in k.pots)+1], 3)
                else:
                    choices += closest([c for c in transfer(k) if c not in dict(items)], 2)''')
Path('build/enhance/cross.py').write_text(f)
f=Path('src/cross_probe.py').read_text(encoding='utf-8-sig')
f=f.replace('    for mode in opt.mode:', '    for mode in opt.mode:\n        cross.cached_search.cache_clear()\n        cross.EXPERIMENT=int(mode)').replace('actor = cross.Cross(int(mode) if mode.isdigit() else option, role)', 'actor = cross.Cross(5, role)')
Path('build/enhance/probe.py').write_text(f.replace('__file__).parent / "model.npz"','__file__).parents[2] / "src" / "model.npz"').replace('__file__).resolve().parents[1]','__file__).resolve().parents[2]'))


