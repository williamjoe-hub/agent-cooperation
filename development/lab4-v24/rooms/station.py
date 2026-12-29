"""Offline stress diagnosis. Enumerate counterfactual visible inventory and posture."""
from rapid import *
from collections import Counter

def analyze(name,mode,j,t):
    k=kitchen(initial(public()[9],2))
    i=j//6
    actor=Quick(Fixed(name,[88],1),k)
    tr=read(D/'gallery'/(name+'-'+mode+f'.t{i}.json'))[j%6]
    s,b,h,g,p,it,u,v,*_=tr[t];p=tuple(p);it=tuple(map(tuple,it));q=b//4
    print(name,j,t,(s,b,h,g,p,it))
    def scores(p,h,it):
        row=[]
        for u in k.moves:
            if u//4==q:continue
            z=(u,b,h,g,p,it)
            actor.act(z,t,0)
            prob=np.diff([0]+actor.cache[z,t>360]);leave=0
            for a in range(4):
                if k.moves[b][a]//4 not in(q,u//4):leave+=prob[a]
            row.append((round(float(leave),4),u))
        return row
    for P in (p,(21,0),(19,0),(23,0),(0,0)):
        out=[]
        for hand in (1,3,5,9):
            r=sorted(scores(P,hand,it),reverse=True)
            plots=[u for v,u in r if v>.2][:5]
            out.append((hand,r[0],plots,len([u for v,u in r if v>.05])))
        print(P,out)
if __name__=='__main__':
    for n,j,t in [(12,5,234),(12,1,300),(12,9,256),(13,3,260),(15,0,260)]:
        analyze('pg24_'+str(n),'market-raw-90',j,t)
