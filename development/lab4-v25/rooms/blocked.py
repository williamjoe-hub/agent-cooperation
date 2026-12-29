"""Offline analysis of long station blocks, using only designated development actors."""
from drive import *
from robust import journeys
from collections import defaultdict

def leave(model,z,t):
    a,b,h,g,p,items=z
    row=model.probabilities(z,t,1)
    y=sum((row[j]-(0 if j==0 else row[j-1]))for j in range(4)if model.k.moves[b][j]//4 not in(b//4,a//4))
    return y
def reach(k,start,block):
    dist={start:0};queue=[start]
    for s in queue:
        for v in k.moves[s][:4]:
            if v//4==block or v in dist:continue
            queue.append(v);dist[v]=dist[s]+1
    return dist
def phases(tr):
    start=0
    while start<400:
        s,b,h,g,ps,it=tr[start][:6];t=start+1
        while t<400 and tr[t][1]//4==b//4 and tr[t][2:4]==[h,g]:t+=1
        if t-start>=28:
            x=(t+start)//2
            yield t-start,x,restore(tr[x],0)
        start=t
def trace(name,tag,mode):
    data,traces=source(name,tag,mode)
    k=kitchen(initial(MAP,5));peer=Instant(name,k)
    summary=Counter();sample={}
    for j,tr in enumerate(traces):
        for n,t,z in phases(tr):
            key=z[1:],t>360
            summary[key]+=n;sample[key]=(j,t,z)
    print(name,'stalled',sum(summary.values()),'of',len(traces)*400)
    for key,n in summary.most_common(6):
        j,t,z=sample[key];s,b,h,g,ps,it=z
        queue=reach(k,s,b//4)
        def rank(held,it):
            values=sorted([(round(leave(peer,(x,b,held,g,ps,it),t),6),x)for x in queue],reverse=True)
            return values[:4]
        print(n,j,t,z,rank(h,it))
        if b//4==10 and h==1:
            print('front',[(x,round(leave(peer,(x,b,h,g,ps,it),t),5))for x in queue if x//4 in (11,19)])
            print('plate',rank(5,it))
            spots=[]
            for x in k.counters:
                if x in dict(it) or x not in journeys(k,s,b//4):continue
                r=rank(1,tuple(sorted(it+((x,5),))))
                spots.append((*r[0],x))
            print('plate placed',sorted(spots,reverse=True)[:6])
def tasks(name,tag,mode):
    data,traces=source(name,tag,mode)
    k=kitchen(initial(MAP,5))
    hands=[Counter(),Counter()];hist=[Counter(),Counter()];contacts=[Counter(),Counter()]
    for tr in traces:
        for t,(row,new) in enumerate(zip(tr,tr[1:])):
            for i in (0,1):
                p=row[i]//4;h=row[2+i];g=new[2+i]
                hist[i][p]+=1
                if h!=g:
                    cell=brigade24.face(row[i])
                    hands[i][h,cell,g]+=1
                    if h==3 and cell in k.pots:contacts[i][p]+=1
    div=len(traces)
    def avg(x):return [(k,round(v/div,2))for k,v in x.most_common(9)]
    print(name,np.mean(data['orders']),'their jobs',avg(hands[1]),'our stoves',avg(contacts[0]),'their stoves',avg(contacts[1]))
def events(name,tag,mode,j):
    tr=source(name,tag,mode)[1][j];st=[]
    for t,(row,new)in enumerate(zip(tr,tr[1:])):
        for i in (0,1):
            if row[2+i]!=new[2+i]:
                st.append(str(t)+('A'if not i else'B')+str(brigade24.face(row[i]))+'/'+str(row[i]//4)+'.'+str(new[2+i]))
    print(name,j,' '.join(st))
if __name__=='__main__':
    op=sys.argv[1]
    for g in sys.argv[2:]:
        for name in SETS.get(g,[g]):
            if op=='tasks':tasks(name,'foundation','base')
            elif op=='events':
                for j in (0,1):events(name,'foundation','base',j)
            else:trace(name,'foundation','base')

