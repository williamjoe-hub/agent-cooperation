"""Sparse full-episode integration replay for interventions in baseline action selection."""
from replay24 import *
import guard24
if len(sys.argv)>1 and sys.argv[1].startswith('s'):import care24 as guard24
if len(sys.argv)>1 and sys.argv[1].startswith('r'):import rescue24 as guard24
from check_reserve24 import groups
def key(z):return tuple(z[:4])+(tuple(z[4]),tuple(map(tuple,z[5])))
def episode(data,r,idx,a,cfg,policy=guard24.Monitor):
    m,peer,seed,n,spec=[data[j]for j in('m','peer','seed','n','map')]
    i=r['role'];j=r['slot']
    log=data['traces'][idx]
    k=kitchen(initial(spec,0))
    row=dict(peer=peer,old=r['score'],new=r['score'],idx=j,role=i,left=r['left'],active=r['active'],applied=0,start=400)
    u=policy()
    for t,w in enumerate(log):
        if t and not log[t-1][-1]:
            g=u.choice(k,key(w),i,t,cfg)
            if g is not None and g!=w[6+i]:row['start']=t;break
    else:return row,None
    seed=seed+j*7133
    a.reset([seed+1+i],i)
    b=partner(peer,m,[seed+2-i],1-i)
    o=initial(spec,seed)
    if j%2:o["players"].reverse()
    e=Episode(a,o);u=policy();z=encode(k,o)
    trace=[];total=0
    for t in range(400):
        if t<=row['start']:assert z==key(log[t]),(data['peer'],idx,t,row['start'])
        g=None if e.active else u.choice(k,z,i,t,cfg)
        if g is None:g=old(e,o)
        else:
            # Preserve observation bookkeeping while changing the physical action.
            base=old(e,o)
            if g!=base:
                e.response.reset_motion();e.exchange.clear()
                row['applied']+=1
        bp=b.act_batch([o])[0]
        if t<row['start']:assert bp==log[t][7-i]and g==log[t][6+i]
        x,y=(bp,g) if i else (g,bp)
        trace.append(z+(int(x),int(y),int(e.active)))
        z,inc=step(k,z,x,y)
        total+=inc;o=decode(k,z,t+1)
    row['new']=total
    return row,trace
def run(label,layouts,panel,n,a,trace=False):
    cfg=guard24.selected(label)
    tag='guard'+label
    for layout in layouts:
        for g in panel:
            rows=[]
            for job in jobs(g,layout,n):
                start=time.time();data=cached(*job,a,True);batch=[]
                for idx,r in enumerate(data['runs']):
                    row,log=episode(data,r,idx,a,cfg)
                    rows.append(row)
                    if row['start']<400:
                        print(job[0],job[1],r['role'],r['slot'],row['old'],row['new'],row['applied'],row['start'],flush=True)
                    if trace:batch.append(dict(row,trace=log or data['traces'][idx]))
                if trace:
                    with gzip.open(D/f"trace-{tag}{layout}-{job[1]}.json.gz","wt")as f:json.dump(batch,f,default=int)
            print(tag,layout,g,summarize(rows),flush=True)
            save(D/f"{tag}-{layout}-{g}.json",dict(archive=BASE,rows=rows))
if __name__=='__main__':
    a=newagent()
    for tag in sys.argv[1].split(','):run(tag,sys.argv[2].split(','),sys.argv[3].split(','),int(sys.argv[4]),a,'trace'in sys.argv)

