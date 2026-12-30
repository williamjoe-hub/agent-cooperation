"""Alternative station arrivals that reserve an intersecting tile for one more step."""
from functools import lru_cache
from dynamics import advance17
from freight24 import layout,path
from weather25 import advance,joint

@lru_cache(24576)
def alternate(k,z,i,style,depth):
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    if h==1:sites=k.onions+(k.plates if min(ts)<=21 else ())
    elif h==3:sites=tuple(p for p,t in zip(k.pots,ts)if t>20)
    elif h==5:sites=tuple(p for p,t in zip(k.pots,ts)if t<=21)
    else:sites=k.goals
    if not sites:return ()
    geo=layout(k)
    targets=tuple((c,f,m)for c in sites for f,m in geo.faces[c])
    longest=max(k.dist[c][s]for c in sites)
    if longest<=1:return ()
    limit=min(22,longest+4 if h!=5 else max(longest+3,min(ts)+2))
    w=k.w;floor=geo.floor
    live=[(q,v,ts,it,0,0,1<<(s//4),(),targets)]
    out=[];seen=set()
    one=1<<(s//4)
    for dt in range(limit):
        new=[]
        for q,v,ts,it,earned,holds,bits,hist,targets in live:
            b,nq,nv,nt,ni,r=advance(k,q,v,h,ts,it,style)
            dst=1<<(nq//4)
            if holds and hist:
                ready=hist[-1]&bits
                if ready:
                    remain=[]
                    for c,f,m in targets:
                        if ready&m:
                            if c in k.pots:
                                timer=ts[k.pots.index(c)]
                                if h==5 and timer!=0:
                                    remain.append((c,f,m))
                                    continue
                                if h==3 and timer<=20:continue
                            here=(q,f,v,h,ts,it)if i else(f,q,h,v,ts,it)
                            actor=4 if m&dst else b
                            end,r0=joint(k,here,i,5,actor)
                            if end[2+i]!=h: 
                                if end not in seen:
                                    seen.add(end)
                                    out.append((end,earned+r0,path(geo,hist,f),holds+int(actor!=b)))
                                continue
                        remain.append((c,f,m))
                    targets=tuple(remain)
                    if not targets:continue
            free=bits&~dst
            if free:
                mask=(free|free<<1|free>>1|free<<w|free>>w)&floor&~dst
                new.append((nq,nv,nt,ni,earned+r,holds,mask,hist+(free,),targets))
            if bits&dst and holds<depth and nq//4!=q//4 and dt+2<limit:
                mask=(dst|dst<<1|dst>>1|dst<<w|dst>>w)&floor&~(1<<(q//4))
                new.append((q,v,advance17(ts),it,earned,holds+1,mask,hist+(dst,),targets))
        if not new:break
        if len(new)>7:
            new.sort(key=lambda x:(x[5],-x[6].bit_count()))
            new=new[:7]
        live=new
    return tuple(out)

