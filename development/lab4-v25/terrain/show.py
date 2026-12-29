"""Visible-event diagnostics for saved paired trajectories."""
from bench import *
from collections import Counter
def render(j,pool,n,w,model,lo,hi,moves):
    d=read(samplefile(j,partner(j,pool),n,model))
    k=core.kitchen(initial(d['layout'],0))
    tr=d['traces'][w]
    i=w//n
    print(j,d['who'],model,d['scores'],k.w,k.onions,k.plates,k.pots,k.goals,k.bridge)
    for t in range(lo,min(hi,399)):
        x=tr[t];v=tr[t+1]
        if not moves and x[2:4]==v[2:4] and x[5]==v[5]:continue
        print(t,f'{x[i]//4:2d} {x[i+2]} {x[1-i]//4:2d} {x[3-i]}','^v><.X'[x[6]]+'^v><.X'[x[7]],v[2+i],v[3-i],v[4],v[5],x[10],x[8])
def stat(j,pool,n,model):
    d=read(samplefile(j,partner(j,pool),n,model))
    k=core.kitchen(initial(d['layout'],0))
    for v,tr in enumerate(d['traces']):
        i=v//n
        timeline=[t for t,x in enumerate(tr)if x[8]]
        waits=Counter()
        h=(0,0)
        for t,(x,y)in enumerate(zip(tr,tr[1:])):
            for slot in range(2):
                role=slot^i
                if x[role]//4==y[role]//4:
                    if x[role+2]==y[role+2] and x[role]==y[role]:waits[slot,x[role+2]]+=1
                    elif x[role+2]!=y[role+2]:waits[slot,'work']+=1
                if k.moves[x[role]][x[6+slot]]//4!=y[role]//4:waits[slot,'clash']+=1
        print(j,d['who'],v,model,d['scores'][v],timeline,[waits[0,g]for g in (1,3,5,9,'work','clash')],[waits[1,g]for g in (1,3,5,9,'work','clash')])
if __name__=='__main__':
    select,group,n,index,variants=sys.argv[1:6]
    for j in ranges(select):
        for model in variants.split(','):
            if index=='all':stat(j,group,int(n),model)
            else:render(j,group,int(n),int(index),model,*map(int,(sys.argv[6:]or(0,135,0))))

