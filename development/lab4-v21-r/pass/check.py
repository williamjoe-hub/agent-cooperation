from bench import *
from pass21 import Record,need
def task(job):
    m,name,raw,mode=job
    spec=layout(m);k=kitchen(initial(spec,1))
    s=[]
    for x in raw:
        i=x['i'];watch=Record()
        for t,(z,u,v,d)in enumerate(x['steps']):
            watch.update(z,i)
            if need(k,z,i,watch,mode):
                s.append(x);break
    if not s:return []
    import pass21 as c
    c.MODE=mode
    Episode.act=lambda e,o:BASE(e,o)if e.active else c.choose(e,o,BASE)
    out=[]
    for i in (0,1):
        eligible=[x for x in s if x['i']==i]
        if not eligible:continue
        seeds=[x['s']for x in eligible]
        A.reset([x+101+i for x in seeds],i)
        B=make(name,m,[x+102-i for x in seeds],1-i)
        obs=[initial(spec,x)for x in seeds]
        for j,o in enumerate(obs):
            if (encode(k,o)[i] in k.feed)!=eligible[j]['feed']:o['players'].reverse()
        z=[encode(k,o)for o in obs]
        logs=[{u:v for u,v in x.items()if u!='steps'}|dict(base=x['d'],d=0,changes=0)for x in eligible]
        for j,x in enumerate(eligible):
            assert tuple(x['steps'][0][0][:4])==z[j][:4]
        for t in range(400):
            own=A.act_batch(obs);others=B.act_batch(obs)
            for j,x in enumerate(z):
                u,v=own[j],others[j]
                y,d=step(k,x,*((v,u)if i else(u,v)))
                logs[j]['d']+=d
                r=getattr(A.sessions[j],'r21',None)
                if r and getattr(r,'kind',None):
                    logs[j]['changes']+=1
                    logs[j].setdefault('kind',r.kind)
                z[j]=y;obs[j]=decode(k,y,t+1)
        out.extend(logs)
    print(m,name,[(r.get('kind'),r['base'],r['d'])for r in out],flush=True)
    return out
def summarize(data):
    for key in ['all','kind','p','feed','m']:
        for val in ['all'] if key=='all'else sorted(set(str(r.get(key)) for r in data)):
            x=[r for r in data if key=='all'or str(r.get(key))==val]
            print(val,len(x),sum(r['base']for r in x),sum(r['d']-r['base']for r in x),sum(r['base']==0 for r in x),sum(r['d']==0 for r in x),sum(r['d']>r['base']for r in x),sum(r['d']<r['base']for r in x))
if __name__=='__main__':
    rows=json.loads((D/(sys.argv[1]+'.json')).read_bytes())
    by={}
    for r in rows:
        by.setdefault((r['m'],r['p']),[]).append(r)
    with ProcessPoolExecutor(3)as pool:
        results=sum(pool.map(task,[(m,p,data,int(sys.argv[3]))for (m,p),data in by.items()]),[])
    (D/(sys.argv[2]+'.json')).write_text(json.dumps(results))
    summarize(results)

