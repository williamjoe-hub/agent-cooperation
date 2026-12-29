"""Detect repeated transfers in the current round and split a stalled exchange."""
from track25 import override
from option25 import paths,FAR
def help_turn(k,w,i,x,style):
    z=w.old;prev=w.before
    if prev is None or w.strong(5):return
    s=z[i];q=z[1-i];h=z[2+i];g=z[3-i]
    d=(-k.w,k.w,1,-1);front=q//4+d[q%4];our=s//4+d[s%4]
    if not hasattr(w,'swaps26'):
        w.swaps26=[]
    rack=k.bridge
    t=w.step
    if prev[3-i]!=g:
        v=prev[1-i];c=v//4+d[v%4]
        if c in rack:w.swaps26.append((t,c,g if g!=1 else prev[3-i]))
        else:w.swaps26.clear()
    if not w.swaps26:return
    w.swaps26=[u for u in w.swaps26 if u[0]>=t-18]
    if len(w.swaps26)<(3 if style!=3 else 5):return
    _,c,item=w.swaps26[-1]
    if w.dry<(6 if style!=3 else 10)or sum(u[1]==c for u in w.swaps26)<3:return
    if t-w.swaps26[-1][0]>5 or front!=c and w.still<6:return
    stock=dict(z[5]);y=stock.get(c,0)
    lo=min(z[4]);hi=max(z[4])
    f=paths(k,s)
    free=[v for v in rack if v not in stock and v!=c]
    def nearest(ls):
        return f[min(ls,key=lambda u:f[u].d)].first if ls else None
    def dump():
        private=[v for v in k.counters if v not in rack and v in f and v not in stock]
        if private and (style==1 or not free):return nearest(private)
        return nearest(free or private)
    use_shelf=5 if c==our else f[c].first
    if s in k.feed:
        existing=sum(stock.get(v)==5 for v in rack)
        if h==9:
            target=min(free,key=lambda u:(min(paths(k,q)[u].d,18)+abs(u//k.w-k.goals[0]//k.w)*3,f[u].d),default=None)
            return f[target].first if target is not None else None
        if item==9 and style!=2:
            if h==1:return use_shelf
            return dump()
        wanted=(item==3 and hi>20 or item==5 and lo<=20 or item==9)
        if not wanted:
            if h==1:return use_shelf
            if h==item:return dump()
            if not y and g==item:return None
            if g==1:return dump()
        if g in (item,1):
            if h==1:
                if not existing and lo<=13 and g!=5 and item!=5:return nearest(k.plates)
                if hi>20:return nearest(k.onions)
                return nearest(k.plates)
            if wanted:
                if style==4 and y and g==1:return 4
                return use_shelf
    elif h!=9:
        if h==3 and hi>20 or h==5 and lo<=20:return
        if h==1:
            if item==3 and hi>20 or item==5 and lo<=20 or item==9:
                return use_shelf
            if style==4 and w.dry>35:return use_shelf
        elif g==1 and y or h==item:
            return dump()
def repair(e,o,x,style=1):
    if e.active or not hasattr(e,'track25') or not e.k.bridge:return x
    w=e.track25
    u=help_turn(e.k,w,e.role,x,style)
    if u is None or u==x:return x
    for s in ('score25','bay26'):
        if hasattr(e,s):getattr(e,s).pick=-1
    e.hits26=getattr(e,'hits26',0)+1
    return w.sent(e,override(e,u),11)
def trial(e,o,old,version,more):
    from mill26 import trial as mill
    if e.surface24 not in (2,8):return old(e,o)
    return repair(e,o,mill(e,o,old,2,more),version)

