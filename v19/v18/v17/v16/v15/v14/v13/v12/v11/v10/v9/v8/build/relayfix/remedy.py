def remedy(ep,z,t,mode):
    k,i=ep.k,ep.role
    s,u,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    a=ep.response
    if not hasattr(a,'progress'):
        a.progress=t;a.mate=v;a.pacing=False;a.wary=False
    if a.mate!=v:
        a.mate=v;a.progress=t
    wait=t-a.progress
    if v==1 and min(ts)==0 and wait>=(5 if mode%2==0 else 9):
        a.wary=True
        occ=dict(items)
        top=k.bridge[0]
        if occ.get(top)==5:return 4
        if h==5 and top not in occ:return k.first[top][s]
        if h!=1:
            opts=[b for b in k.counters if b not in occ and b not in k.bridge and s in k.dist[b]]
            if not opts:opts=[b for b in k.bridge[1:] if b not in occ]
            if opts:return k.first[min(opts,key=lambda b:k.dist[b][s])][s]
        if top in occ:return k.first[top][s]
        opts=[p for p,v in items if v==5 and s in k.dist[p]]
        return k.first[min(opts,key=lambda b:k.dist[b][s]) if opts else k.plates[0]][s]
    if mode>=20:return
    if not a.pacing:
        trigger=(a.acc>=14 and min(a.scores)>.12*a.acc) if mode<14 else (a.acc>=20 and a.special and a.generic.error>.12) if mode<16 else (a.special and a.acc>=14) if mode<18 else wait>=7
        if not trigger:return
        a.pacing=True
    if a.wary and h==5 and mode%4 in (0,1) and k.bridge[0] not in dict(items):return k.first[k.bridge[0]][s]
    import relay_handoff
    return relay_handoff.response(ep,z,400-t)

