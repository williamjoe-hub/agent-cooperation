from run import *
def geometry(k):
    d=k.link; o=k.onions[0];b=k.plates[0];g=k.goals[0]
    return min((d[o,p]*3+d[b,p]+d[p,g],d[o,p],d[b,p],d[p,g],d[o,b],d[o,g]) for p in k.pots)
def collect():
    t=json.loads((D.parent/'gener8/trials.json').read_bytes())
    agg={}
    for src in ('checkrelease','pocket','extra'):
        for r in t[src]:
            if r['mode']=='release':continue
            a=agg.setdefault(r['g'],{})
            a[r['mode']]=a.get(r['mode'],0)+sum(r['scores'])
    return agg
if __name__=='__main__':
    a=collect()
    for g in [64402,697119,697120,64401,*sorted(a)]:
        k=kitchen(initial(generate('multiroom',g),1))
        print(g,geometry(k), a[g]['pocket']-a[g]['base'] if g in a else '---')

