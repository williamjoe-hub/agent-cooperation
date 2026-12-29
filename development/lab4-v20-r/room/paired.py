from trace import *
import room20
def stats(results):
    for key in ('9','7','m','b'):
        rows=[(s,d)for m,delta,scores in results if m[0]==key for s,d in zip(scores,delta)]
        if not rows:continue
        print('total',key,len(rows),sum(s for s,d in rows),sum(d for s,d in rows),'zeros',sum(s==0 for s,d in rows),sum(s+d==0 for s,d in rows),'wins/losses',sum(d>0 for s,d in rows),sum(d<0 for s,d in rows))

from work13 import area
def method(e,obs):
    if e.active:return BASE(e,obs)
    return room20.choose(e,obs,BASE)
Episode.act=method
def match(job):
    path,tag=job
    m,name=path.stem.split('_')
    spec,starts,traces,scores=pickle.loads(path.read_bytes())
    n=len(starts)
    k=kitchen(initial(spec,1))
    zone=area(k)
    flags=[]
    for j,tr in enumerate(traces):
        i=j//n
        r=room20.Watch()
        for t,(x,u,v,inc,active) in enumerate(tr):
            if t==0 or tr[t-1][4]:continue
            r.see(x,i)
            if r.activate(k,x,i,zone,not m.isdigit()):
                a=r.action(k,x,i)
                if a is not None:
                    flags.append(t)
                    break
        else:flags.append(400)
    out=[]
    delta=[]
    a=own()
    for j,tr in enumerate(traces):
        i=j//n
        if flags[j]==400:
            out.append(tr)
            delta.append(0)
            continue
        seed=starts[j%n]
        b=actor(name,m,[seed+102-i],1-i)
        a.reset([seed+101+i],i)
        o=initial(spec,seed)
        if (j%n)%2:o['players'].reverse()
        x=encode(k,o)
        rec=[]
        for t in range(400):
            u=a.act_batch([o])[0]
            v=b.act_batch([o])[0]
            y,inc=step(k,x,*((v,u)if i else(u,v)))
            if t<flags[j]:assert x==tr[t][0]and u==tr[t][1]and v==tr[t][2],(path,j,t)
            rec.append((x,u,v,inc,a.sessions[0].active))
            o=decode(k,y,t+1)
            x=y
        out.append(rec)
        delta.append(sum(r[3]for r in rec)-scores[j])
    values=[a+b for a,b in zip(delta,scores)]
    if tag!='-':(here/tag/path.name).write_bytes(pickle.dumps([spec,starts,out,values]))
    print(path.stem,scores,delta,sum(delta),flags,flush=True)
    return m,delta,scores
if __name__=='__main__':
    tag=sys.argv[2]
    if tag!='-':(here/tag).mkdir(exist_ok=True)
    with ProcessPoolExecutor(3)as pool:
        rows=list(pool.map(match,[(p,tag)for p in sorted((here/sys.argv[1]).glob('*.pickle'),reverse=True)if len(sys.argv)==3 or p.name[0]in sys.argv[3]]))
    stats(rows)
