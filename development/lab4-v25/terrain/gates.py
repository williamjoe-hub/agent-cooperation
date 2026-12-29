from bench import *
from weather25 import Log
from spring25 import eligible,GATES
from collections import defaultdict
def check(js,pools):
    out=defaultdict(list)
    for j in ranges(js):
        k=core.kitchen(initial(map_for(j),21000307))
        for group in pools.split(','):
            who=partner(j,group)
            data=read(samplefile(j,who,2,CONTROL))
            key=(data['layout']['family'],'rules'if who in STYLES else 'other')
            for v,tr in enumerate(data['traces']):
                r=Log()
                hist=[]
                for rec in tr:
                    if not rec[9]:
                        r.see(k,rec[:6],v//2)
                        r.last=rec[6]
                        hist.append((r.t,min(r.fail),r.short,r.events,r.peer_hand,r.still,min(r.cost)))
                counts=[]
                for mode in range(3):
                    a=Log();hits=0
                    for t,loss,s,e,p,idle,cost in hist:
                        a.t=t;a.fail=[loss];a.short=s;a.events=e;a.peer_hand=p;a.still=idle
                        a.cool=max(0,a.cool-1)
                        if eligible(a,mode):hits+=1
                    counts.append(hits)
                out[key].append(counts)
    for key,lst in sorted(out.items()):
        x=np.array(lst)
        print(key,len(lst),'frames',np.round(x.mean(0),1),'any',(x>0).sum(0),'long',(x>80).sum(0))
if __name__=='__main__':check(*sys.argv[1:3])
