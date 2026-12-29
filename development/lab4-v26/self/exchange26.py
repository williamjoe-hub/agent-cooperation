"""Rank handoffs by the loaded and empty trips they replace."""
from functools import lru_cache
from stock25 import choices

@lru_cache(16)
def proposals(k):
    faces={c:[s for s,d in k.dist[c].items()if d==1]for c in k.counters}
    direct=choices(k)
    ready={h:[c for v,c,i,*_ in direct if i==h]for h in (1,2,3)}
    costs={}
    for h,src,dst in ((1,k.onions,k.pots),(2,k.plates,k.pots),(3,k.pots,k.goals)):
        for a in src:
            for b in dst:
                pot=a if h==3 else b
                ranks={}
                for c,U in faces.items():
                    if not U:continue
                    for other in k.pots+k.goals:
                        for nxt in k.onions+k.plates:
                            u,s=min((k.dist[a][s]+k.dist[nxt][s],s)for s in U)
                            v,t=min((k.dist[other][t]+k.dist[b][t],t)for t in U)
                            approach=k.dist[a][s]+k.dist[b][t]
                            loaded=k.link[a,b];empty=k.link[other,nxt]
                            idle=min(k.link[other,p]for p in k.onions+k.plates)
                            base=u+v-loaded-empty
                            feed=int(h==1 and nxt in k.plates)
                            rr=(base+0.4*(empty-idle)+0.12*abs(u-v)+0.24*(u+v)
                                +0.25*approach-0.38*feed)
                            swap=base+0.08*abs(u-v)+0.12*(u+v)-0.65*feed
                            wait=(k.dist[nxt][s]+k.dist[other][t]+0.3*(u+v)-0.7*feed)
                            edge=max(u,v)+0.1*abs(u-v)+0.28*approach-0.9*feed
                            for label,r in zip(('pair','swap','buffer','turn'),(rr,swap,wait,edge)):
                                key=label,c
                                ranks[key]=min(ranks.get(key,1000.0),r)
                for (method,c),value in ranks.items():
                    costs[method,h,pot,c]=value
    groups={}
    def add(label,pairs):
        record={}
        for c,h in pairs:
            record[c]=record.get(c,0)|(1<<h)
        if not record:return
        groups[label]=tuple(sorted(record.items()))
    for mode in ('pair','swap','buffer','turn'):
        ordered={}
        perpot={}
        for h in (1,2,3):
            rows={};share=[]
            for p in k.pots:
                ranked=[(costs[mode,h,p,c],c)for c in k.counters if (mode,h,p,c)in costs]
                if not ranked:continue
                share.append((min(ranked)[1],h))
                for value,c in ranked:rows[c]=min(rows.get(c,999.0),value)
            ordered[h]=[(c,h)for c in sorted(rows,key=lambda c:(rows[c],c))]
            perpot[h]=share
        o,p,s=ordered[1][:1],ordered[2][:1],ordered[3][:1]
        co=[(c,1)for c in ready[1][:1]]
        cs=[(c,3)for c in ready[3][:1]]
        for tag,rows in (
            ('os',o+s),('ops',o+p+s),('oos',perpot[1]+s),('oss',o+perpot[3]),
            ('opp',o+perpot[2]),('supply',co+o+s),('ret',o+s+cs),
            ('link',co+p+s),('work',co+o+p),('run',co+p+cs),
            ('tray',co+perpot[2]),('pots',perpot[1]+cs)):
            add(mode+'_'+tag,rows)
    return groups


@lru_cache(16)
def exchanges(k):
    groups={}
    for name,entries in proposals(k).items():groups.setdefault(entries,name)
    return groups

