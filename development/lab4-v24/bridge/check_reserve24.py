from replay24 import *
from reserve24 import *
if len(sys.argv)>1 and sys.argv[1].startswith("line"):
    from horizon24 import OPTIONS as CASES,Scheduler as Pace
groups.update(unseen=['cedar','runner','azure','mango','luna'])
groups.update(checknew=["azure","luna","mango","runner","cedar","tide","lagoon","quartz","glow","kiwi","delta","rose","neural","sky","oak","indigo","mint","weave","coop","moss","flint","lime","bronze","pine"])
groups.update(unseen2=['sky','oak','azure','neural','sous','tide','clay','runner','quartz','rose','mint','pilot','luna','flint','moss','lagoon','pine','lime','bronze','delta','glow','weave','coop','indigo','balanced','delivery','patient'])
def rollout(data,code,trace=False):
    f=CASES[code]
    def factory(k,side,i,j):
        if side:return None
        session=Pace()
        return lambda z,i,t:session.act(k,z,i,t,f)
    k=kitchen(initial(data['map'],0))
    tagged=[]
    for r,log in zip(data['runs'],data['traces']):
        tagged.append(dict(peer=data['peer'],old=r['score'],new=r['score'],idx=r['slot'],role=r['role'],left=r['left'],active=r['active'],applied=0,trace=log if trace else []))
        if not r['left']:continue
        session=Pace()
        for t in range(r['active']+1,400):
            if session.act(k,log[t],r['role'],t,f)is not None:
                return counter(data,[None,None],save_trace=trace,factory=factory)
    return tagged
def main(tag,m,panel,n=4,trace=False):
    for g in panel:
        rows=[]
        for job in jobs(g,m,n):
            start=time.time();data=cached(*job,None,True)
            trial=rollout(data,tag,trace)
            if trace:
                with gzip.open(D/f"trace-{tag}{m}-{job[1]}.json.gz","wt")as fp:json.dump(trial,fp,default=int)
            for row in trial:row.pop('trace')
            rows.extend(trial)
            print(job[0],job[1],summarize(trial)[1],round(time.time()-start,2),flush=True)
        print(tag,m,g,summarize(rows),flush=True)
        save(D/f"{tag}-{m}-{g}.json",dict(archive=BASE,rows=rows))
if __name__=='__main__':
    for tag in sys.argv[1].split(','):
        for m in sys.argv[2].split(','):main(tag,m,sys.argv[3].split(','),int(sys.argv[4]),'trace'in sys.argv)

