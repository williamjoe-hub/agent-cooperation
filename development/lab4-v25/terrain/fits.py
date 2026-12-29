from bench import *
from grain25 import Learner
from collections import Counter
def main(js,pool):
    for j in ranges(js):
        if j%5==3:continue
        who=partner(j,pool)
        d=read(samplefile(j,who,2,CONTROL))
        k=core.kitchen(initial(map_for(j),0))
        summary=[]
        for w,tr in enumerate(d['traces']):
            i=w//2
            r=Learner()
            for row in tr:
                if not row[9]:
                    r.observe(k,row[:6],i)
                    r.last=row[6]
            summary.append((round(1-min(r.fail)/max(1,r.t),2),round(r.accuracy,2),r.model,r.loads,r.goal,r.shelf))
        mean=lambda p:round(sum(v[p]for v in summary)/4,2)
        print(j,d['layout']['family'][:2],who,d['scores'],mean(0),mean(1),[v[2]for v in summary],mean(3),mean(4),mean(5),flush=True)
        purge()
if __name__=='__main__':main(*sys.argv[1:3])

