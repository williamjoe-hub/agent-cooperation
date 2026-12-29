"""Offline diagnostic of motion near long-lived obstacles in the development bank."""
from rapid import Quick,Fixed,WARM,initial,kitchen,public,D,decode,encode
from collections import defaultdict
import numpy as np,json,sys
from robust import journeys
def frames(paths):
    for f in paths:
        role=int(f.stem[-1])
        for tr in json.loads(f.read_bytes()):
            start=0
            while start<399:
                s,q,h,g,ps,it,*r=tr[start]
                stop=start+1
                while stop<400 and tr[stop][1]//4==q//4 and tr[stop][3]==g:
                    stop+=1
                if stop-start>=12:
                    step=start+(stop-start)//2
                    s,q,h,g,ps,it,*r=tr[step]
                    yield stop-start,step,(s,q,h,g,tuple(ps),tuple(map(tuple,it)))
                start=stop
def eval(n,tag,mode):
    k=kitchen(initial(public()[9],1))
    actor=Quick(Fixed(n,[238],1),k)
    result=defaultdict(list)
    for length,t,z in frames((D/tag).glob(n+'-'+mode+'.t*.json')):
        s,q,h,g,ps,it=z
        frontier={s:0};queue=[s]
        for u in queue:
            for nextpose in k.moves[u][:4]:
                if nextpose//4==q//4 or nextpose in frontier:continue
                frontier[nextpose]=frontier[u]+1;queue.append(nextpose)
        row=[]
        for u,c in frontier.items():
            zz=(u,q,h,g,ps,it)
            actor.act(zz,t,0)
            y=np.diff([0]+actor.cache[zz,t>360])
            p=0
            for j in range(4):
                a=k.moves[q][j]//4
                if a not in (q//4,u//4):p+=y[j]
            row.append((float(p),c,u))
        best,steps,pose=max(row)
        near=max((p,c,u)for p,c,u in row if c<=3)
        result[(q//4,g)].append((length,row[0][0],near[0],best,steps,pose,s,h,ps,it))
    print(n,tag,mode)
    for key,vals in sorted(result.items(),key=lambda x:-sum(r[0]for r in x[1]))[:10]:
        means=np.mean([r[:5]for r in vals],axis=0)
        print(key,len(vals),means.round(4).tolist(),sorted([(r[0],r[5],r[6],r[7],r[8])for r in vals],reverse=True)[:5])
if __name__=='__main__':
    for n in WARM:eval(n,*sys.argv[1:])
