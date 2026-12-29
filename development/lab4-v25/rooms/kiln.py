"""Acyclic single-stove event graph. Reserve cooking time for trips to the ingredient station."""
from hall import MAP,kitchen,initial
from functools import lru_cache
from brigade24 import BITS,WALL
from robust import journeys
@lru_cache(2048)
def paths(k,s,h,block=-1):
    if h==1:targets=(9,61)+WALL
    elif h==3:targets=(32,)+(WALL if s//4%9<=2 else ())
    elif h==5:targets=(32,)
    else:targets=(17,)
    options=journeys(k,s,block)
    return tuple((cell,end,path) for cell in targets for end,path in options.get(cell,())
                 if cell not in BITS or end//4==cell+(1 if h==1 else -1))
def events(k,s,h,theta,stock,n,cap,mask,block=-1):
    needed=3*(n-1)+max(0,theta-20)
    for cell,end,path in paths(k,s,h,block):
        t=len(path);w=stock;g=1
        if h==1:
            if cell==61:
                if theta>20:continue
                g=5
            elif cell==9:
                if w.bit_count()>=needed:continue
                g=3
            else:
                if theta<=20 or not w&BITS[cell]:continue
                w^=BITS[cell];g=3
        elif h==3:
            if cell==32:
                if theta<=20:continue
            else:
                bit=BITS[cell]
                if w&bit or not mask&bit or w.bit_count()>=cap:continue
                w|=bit
        elif h==5:
            if theta>20:continue
            t=max(t,theta+1);g=9
        v=theta if theta>20 else max(0,theta-t)
        if cell==32:
            v=23 if h==5 else 19 if theta==21 else theta-1
        yield t,(end,g,v,w,n-int(cell==17)),cell,path
@lru_cache(52000)
def eta(k,s,h,theta,stock,n,cap,mask):
    if n<=0:return 0
    best=888
    for dt,child,cell,path in events(k,s,h,theta,stock,n,cap,mask):
        best=min(best,dt+eta(k,*child,cap,mask))
    return best
def plan(k,s,h,theta,stock,n,cap,mask):
    path=[];total=0
    while n>0:
        choices=[(dt+eta(k,*child,cap,mask),dt,cell,child)
                  for dt,child,cell,p in events(k,s,h,theta,stock,n,cap,mask)]
        if not choices:return None
        _,dt,cell,(s,h,theta,stock,n)=min(choices)
        total+=dt
        path.append((cell,s//4,total))
    return path
if __name__=='__main__':
    k=kitchen(initial(MAP,5))
    for capacity in range(1,5):
        for mask in (15,3,6,12,7,14):
            times=[eta(k,43,1,23,0,n,capacity,mask)for n in range(1,7)]
            print(capacity,mask,times)
            if mask==15:
                print(' '.join('%s/%s+%s'%x for x in plan(k,43,1,23,0,6,capacity,mask)))
    print(eta.cache_info())

