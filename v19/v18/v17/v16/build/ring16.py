"""Manage the last free onion slot at a stove with a single entry."""
from dynamics import encode
from robust import journeys
from work_invite import routes
def backup(r,k,z,i,m,a):
    s,q,x,y,t,it=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
    gap=sum(max(0,u-20)for u in t)
    heat=min(t)
    if r.n<6 or r.error()<.185:return
    if m in (8,9,10,11,12,13):
        shared=next(v//4 for v,d in k.dist[k.pots[0]].items() if d==1)
        if t==(0,0) and y==3 and r.held>=9 and m not in (12,13):
            if x!=5:
                if x==1:return k.first[k.plates[0]][s]
                cans=[(len(p),p)for c in k.counters if c not in it for f,p in journeys(k,s,q//4).get(c,())]
                if cans:return min(cans)[1][0]
                return
            if q//4!=shared or s//4==shared:return k.first[k.pots[0]][s]
            adj=[v//4 for v in k.moves[q][:4]if v//4!=shared]
            beat=r.held
            v=adj[(beat//(36 if m==8 else 70)+int(m==9))%len(adj)]
            if s//4==v:return k.first[k.pots[0]][s]
            path=min((p for c,p in routes(k,s,shared).items()if c//4==v),key=len,default=None)
            if path:return path[0]
        if m in (10,11,12,13) and gap==1 and y!=5 and x==3 and a==5 and s//4==shared:
            if y==3 or (m in (11,13) and y==1):
                cans=[(len(p),p)for c in k.counters if c not in it for f,p in journeys(k,s,q//4).get(c,())]
                if cans:return min(cans)[1][0]
        return
    if m in (1,2,3,4) and heat<=20:
        limited=gap==1 and y==3 or m in (2,3,4) and gap==1 and y==1
        if x==3 and limited and min(t)<= (20 if y==3 else 12) and r.freeze<18:
            cans=[(len(p),p)for c in k.counters if c not in it for f,p in journeys(k,s,q//4).get(c,())]
            if cans:return min(cans)[1][0]
        if x==1 and gap<=1 and y==3 and r.freeze<13:return k.first[k.plates[0]][s]
    if m in (3,4,5,6,7) and r.idle>=5 and r.held>=10 and r.quiet>7:
        p=next((p for p in k.pots if any(k.dist[p][v]==1 for v in range(4*(q//4),4*(q//4)+4))),None)
        if p is None:return
        adj=[v//4 for v in k.moves[q][:4]if v//4!=q//4]
        if not adj:return
        beat=r.idle
        if m in (3,5):
            v=adj[(beat//43)%len(adj)]
            if s//4==v:return k.first[p][s]
            path=min((p for c,p in routes(k,s,q//4).items()if c//4==v),key=len,default=None)
            if path:return path[0]
        else:
            shelf=journeys(k,s,q//4)
            targets=[]
            if x==1:
                targets=[p for p in k.plates+k.onions]+list(it)
            elif x in (3,5,9):
                targets=[p for p in k.counters if p not in it]
            if not hasattr(r,'tried16'):r.tried16={}
            options=[(len(path)+r.tried16.get((x,c),0)*8,c,path) for c in targets for f,path in shelf.get(c,())]
            if options:
                _,c,path=min(options)
                if len(path)==1:r.tried16[x,c]=1+r.tried16.get((x,c),0)
                return path[0]
def enable(mode):
    import switch16
    base=switch16.choose
    def choose(e,obs,old):
        a=base(e,obs,old)
        if e.config16[0]==24:
            r=e.rec16
            b=backup(r,e.k,encode(e.k,obs),e.role,mode,a)
            if b is not None and a!=b:
                r.last=b
                e.response.reset_motion()
                e.exchange.clear()
                return b
        return a
    switch16.choose=choose
