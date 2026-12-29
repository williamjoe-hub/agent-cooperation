"""Profile cold starts with CPU and wall clock split by phase, no prefix replay."""
from bench import *
def report(j,who,n,variant,extra='-direct'):
    d=read(samplefile(j,who,n,variant+extra))
    assert not d.get('replay')
    old=samplefile(j,who,n,variant)
    if old.exists():
        match=read(old)
        assert d['traces']==match['traces'],(j,who,variant)
    for i in (0,1):
        wall=d['timings'][400*i:400*i+400]
        cpu=d['cpu'][400*i:400*i+400]
        mem=[v[-2]for v in d['memory']if v[0]==i]
        top=sorted(range(400),key=cpu.__getitem__,reverse=True)[:6]
        peak=[(t,round(cpu[t],2),round(wall[t],2))for t in top]
        cum=[round(sum(cpu[t:u]),2)for t,u in[(0,2),(2,8),(8,20),(20,400)]]
        clash=[sum(bool(x[9])for x in tr)for tr in d['traces'][n*i:n*(i+1)]]
        print(j,who,variant,i,round(sum(cpu),2),round(sum(wall),2),cum,peak,round(max(mem),1),clash,flush=True)
if __name__=='__main__':
    js,pools,n,models=sys.argv[1:5]
    n=int(n)
    agent=submission.Agent(BASE)
    for j in ranges(js):
        for p in pools.split(','):
            who=partner(j,p)
            for v in models.split(','):
                purge()
                run(agent,j,who,n,v,fresh=True,extra='-direct')
                report(j,who,n,v)
                purge()

