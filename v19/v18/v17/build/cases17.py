"""Inspect the longest stalled stretches of the development and held-out rollouts."""
from lab17 import *
sys.path.insert(0,str(P12/'build/drift12'))
from submission import Agent
from dynamics import *
from core import kitchen
import fixed
from collections import Counter
def show(idx,role,j,trial=0):
    fixed.D=D/'validation'
    seed=55141718
    if trial:
        fixed.D/='trial'+str(trial)
        name='trial' if trial<3 else 'outside'
        row=next(x for x in read(D/'validation'/f'{name}-v16.json')['rows'] if x['idx']==idx and x['trial']==trial)
        seed=row['seed']
    spec=public()[idx]
    key=seed+idx*100+j
    o=initial(spec,key)
    if j%2:o['players'].reverse()
    k=kitchen(o)
    z=encode(k,o)
    a=Agent(R/'src')
    a.reset([key+1+role],role)
    b=fixed.Fixed('adjusted',idx,[key+2-role],1-role)
    hist=[]
    count=0
    def loc(s):return f'{s//4%k.w}{s//4//k.w}'+('udrl'[s%4])
    for t in range(400):
        x,y=a.act_batch([o])[0],b.act_batch([o])[0]
        hist.append((loc(z[role]),z[role+2],int(x),loc(z[1-role]),z[3-role],int(y),z[4],z[5]))
        if role:x,y=y,x
        z,r=step(k,z,x,y)
        o=decode(k,z,t+1)
        count+=r
    print(idx,role,j,trial,'score',count,'mismatch',a.sessions[0].new17.error())
    for t in (0,100,200,300):
        print(t,Counter(hist[t:t+100]).most_common(2))
if __name__=='__main__':
    for r in [(1,1,15),(4,0,3),(4,0,17),(4,1,4),(4,1,18),(5,1,3),(7,0,20)]:show(*r)
