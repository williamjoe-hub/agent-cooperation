"""Finite-horizon service control with forecasts of the partner's next deliveries."""
from functools import lru_cache
from operator import itemgetter
from dynamics import encode,advance17
from district25 import edges,speed
from freight24 import layout,path,stock_value,merit
from express25 import leg
from cross import Cross
from weather25 import Log,joint,advance,predict
from work13 import area
MODE=0
CONFIG=((154,14,5,1,True),(162,12,5,1,False),(134,10,5,0,True),(173,16,6,1,True),(197,18,6,3,True),(143,11,4,2,True),
        (141,12,5,4,True),(147,12,5,5,True),(136,11,5,6,True),(162,15,5,6,False),
        (82,5,6,0,False),(96,6,6,1,False),(84,6,6,4,False),(106,7,6,4,False),(68,4,5,0,False),
        (139,10,6,7,True),(167,13,6,8,True),(152,12,6,7,True))

@lru_cache(32768)
def combined(k,z,i,style,var):
    candidates=edges(k,z,i,style,var if var<7 else 0)
    known={c for c,_,_,_ in candidates}
    out=[]
    for c in Cross.options17(k,i,True,z):
        end,r,seq,_=leg(k,i,style,True,z,c)
        if end[2+i]==z[2+i] or end in known:continue
        known.add(end)
        out.append((end,r,seq,0))
    if var>=7:
        from switchyard25 import alternate
        for end,r,seq,delay in alternate(k,z,i,style,var-6):
            if end not in known:
                known.add(end)
                out.append((end,r,seq,delay))
    return candidates+tuple(out)
@lru_cache(12288)
def yield_to(k,z,i,style,count):
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    geo=layout(k)
    bits=1<<(s//4)
    hist=[]
    w=k.w
    for t in range(count):
        b,nq,nv,nt,ni,r=advance(k,q,v,h,ts,it,style)
        dst=1<<(nq//4)
        live=bits&~dst
        if not live:
            nq,nv,nt,ni,r=q,v,advance17(ts),it,0
            dst=1<<(q//4)
            live=bits
        hist.append(live)
        bits=(live|live<<1|live>>1|live<<w|live>>w)&geo.floor&~dst
        if r:
            cell=(live&-live).bit_length()-1
            return path(geo,hist+[live],cell*4)[:-2]
        if not nv==9 and not ni and min(nt)>20:return ()
        q,v,ts,it=nq,nv,nt,ni
    return ()

def partial(k,z,i,style,seq,h):
    gain=0;d=0
    for t,a in enumerate(seq[:h]):
        z,r=joint(k,z,i,a,predict(k,z,1-i,style))
        if r:gain+=r;d=t+1
    return gain,d

def flatten(node,seq):
    while node[5]is not None:
        seq=node[6]+seq
        node=node[5]
    return seq

@lru_cache(3072)
def plan(k,z,i,style,h,mode):
    cap,width,tick,var,direct=CONFIG[mode]
    last=h<=cap
    stop=min(h,cap)
    rate=speed(k)
    price=.91/rate
    pools=[{}for _ in range(stop+1)]
    pools[0][z]=(0.,z,0,0,0.,None,None)
    seen=[{} for n in range(2*stop+5)]
    key=itemgetter(0)
    best=-1e12
    path=None
    actual=(0,-999)
    for idx,bucket in enumerate(pools):
        if not bucket:continue
        budget=width
        for parent in sorted(bucket.values(),key=key,reverse=True):
            _,x,t,n,bonus,_,_=parent
            if seen[n].get(x,999)<=t:continue
            seen[n][x]=t
            val=stock_value(k,x)
            if last and h-t<=23 and n+1>=actual[0] and (x[3-i]in(5,9)or x[3-i]==1 and min(x[4])<=9):
                done=yield_to(k,x,i,style,h-t)
                if done and (n+1,-t-len(done))>actual:
                    actual=n+1,-t-len(done)
                    path=parent,done
            arcs=combined(k,x,i,style,var)if direct else edges(k,x,i,style,var)
            if not arcs:continue
            budget-=1
            for y,r,actions,delay in arcs:
                dt=t+len(actions)
                count=n+r
                if seen[count].get(y,999)<=dt:continue
                if last and r and count>=actual[0]:
                    gain,when=(r,len(actions))if dt<=h else partial(k,x,i,style,actions,h-t)
                    if gain and (n+gain,-t-when)>actual:
                        actual=n+gain,-t-when
                        path=parent,actions[:when]
                value=stock_value(k,y)
                extra=bonus+.0031*(stop-dt)*(r+value-val)-.006*delay
                rank=count+value+extra-dt*price
                if dt>=stop:
                    if not actual[0] and rank>best:best,path=rank,(parent,actions)
                    continue
                dest=pools[max(idx+1,dt//tick)]
                old=dest.get(y)
                if not old or rank>old[0]:dest[y]=(rank,y,dt,count,extra,parent,actions)
            if not budget:break
        pools[idx]=None
    if path:return flatten(*path)
    return ()

def act(k,z,i,r,h,mode):
    r.see(k,z,i)
    if not r.accept(k,z,i,9)or r.count>=3:return
    if not r.route:
        seq=plan(k,z,i,r.style,min(h,CONFIG[mode][0]+1),mode)
        if not seq:
            r.active=False
            r.cool=3
            return
        r.commit(k,z,i,seq,44)
    return r.route.pop()[1]

def choose(e,o,old):
    if area(e.k)<0:return old(e,o)
    if not hasattr(e,'clock25'):e.clock25=Log()
    r=e.clock25
    a=act(e.k,encode(e.k,o),e.role,r,o['remaining'],MODE)
    return r.send(e,o,old,a)
