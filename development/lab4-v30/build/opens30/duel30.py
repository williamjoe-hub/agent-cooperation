from meta30 import *
from dynamics import decode
import submission
def duel(name):
    data=json.loads(name.with_suffix('.json').read_text())
    agents=[submission.Agent(SRC) for _ in range(2)]
    for tag,row in data.items():
        if tag=='sha256':continue
        m=int(tag);k,board=spec(m)
        for variant in (0,1):
            if variant:
                for a in agents:a.anchors29=load_library(name)
            result=collections.Counter();ts=time.perf_counter();worst=0
            cases=row['starts']
            for h in range(0,len(cases),16):
                bunch=cases[h:h+16]
                for i,a in enumerate(agents):a.reset([None]*len(bunch),i)
                states=[(u,v,1,1,(23,23),()) for u,v,*_ in bunch]
                score=[0]*len(states)
                for t in range(400):
                    obs=[decode(k,z,t)for z in states]
                    tic=time.perf_counter();acts=[a.act_batch(obs)for a in agents];worst=max(worst,time.perf_counter()-tic)
                    for j,pair in enumerate(zip(*acts)):
                        states[j],r=step(k,states[j],*pair);score[j]+=r
                result.update(score)
                for s,c in zip(score,bunch):assert s==c[2+variant],(m,c,s)
            print('m',m,'new',variant,'duels',dict(result),'s',round(time.perf_counter()-ts,2),'slowest joint batch',round(worst,4))
if __name__=='__main__':duel(HERE/sys.argv[1])
