"""Paired long-handoff verification, with exact replay from step 0 for changed games."""
from replay24 import *
import ferry_late24 as ferry24
groups.update(unseen=['cedar','runner','azure','mango','luna'])
groups.update(checknew=['azure','luna','mango','runner','cedar','tide','lagoon','quartz','glow','kiwi','delta','rose','neural','sky','oak','indigo','mint','weave','coop','moss','flint','lime','bronze','pine'])
groups.update(unseen2=['sky','oak','azure','neural','sous','tide','clay','runner','quartz','rose','mint','pilot','luna','flint','moss','lagoon','pine','lime','bronze','delta','glow','weave','coop','indigo','balanced','delivery','patient'])
def canonical(w):return tuple(w[:4])+(tuple(w[4]),tuple(map(tuple,w[5])))
def audit_one(data,r,row,a,force=False):
    m,name,seed,n,spec=[data[j]for j in ('m','peer','seed','n','map')]
    role=r['role'];j=r['slot'];log=data['traces'][row]
    k=kitchen(initial(spec,0));assert ferry24.eligible(k)
    result=dict(peer=name,old=r['score'],new=r['score'],idx=j,role=role,left=r['left'],active=r['active'],start=400)
    observer=ferry24.Monitor()
    # Until the first changed physical action, the old controller has been called
    # exactly once per observation and its state is unchanged by the wrapper.
    for t,w in enumerate(log):
        if t and not log[t-1][-1]:
            proposal=observer.choice(k,canonical(w),role,t)
            if proposal is not None and proposal!=w[6+role]:
                result['start']=t
                break
    if result['start']==400 and not force:return result
    seed=seed+j*7133
    a.reset([seed+1+role],role)
    b=partner(name,m,[seed+2-role],1-role)
    o=initial(spec,seed)
    if j%2:o['players'].reverse()
    e=Episode(a,o);z=encode(k,o);total=0
    for t in range(400):
        if t<=result['start']:assert z==canonical(log[t]),(name,row,t)
        u=old(e,o) if e.active else ferry24.choose(e,o,old)
        mate=b.act_batch([o])[0]
        if t<result['start']:assert mate==log[t][7-role]and u==log[t][6+role]
        x,y=(mate,u)if role else(u,mate)
        z,inc=step(k,z,x,y);total+=inc
        o=decode(k,z,t+1)
    result['new']=total
    if result['start']==400:assert total==r['score']
    return result
def verify(layout,g,n,agent,force=False):
    out=[]
    for job in jobs(g,layout,n):
        data=cached(*job,agent,True)
        for idx,r in enumerate(data['runs']):
            trial=audit_one(data,r,idx,agent,force)
            out.append(trial)
            if trial['start']<400:
                print(*job[:2],trial['role'],trial['idx'],trial['old'],trial['new'],trial['start'],flush=True)
    print('ferry24',layout,g,summarize(out),flush=True)
    save(D/f'audit-late-{layout}-{g}.json',dict(archive=BASE,rows=out))
    return out
if __name__=='__main__':
    a=newagent()
    for m in sys.argv[1].split(','):
        results=[]
        for group in sys.argv[2].split(','):results.extend(verify(m,group,int(sys.argv[3]),a,'full' in sys.argv))
        print('aggregate',m,summarize(results),flush=True)

