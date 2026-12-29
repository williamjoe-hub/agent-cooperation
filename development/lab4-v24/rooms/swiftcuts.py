"""Estimate permanent takeover after a predicate first fires on a nominal match."""
from quick import *
import almanac as cuts,importlib
from collections import Counter

def episode(k,actor,guard,mode,tr,i,j,t0,c):
    if t0==400:return sum(row[8] for row in tr)
    guard=guard()
    last=4
    for t in range(t0+1):
        s,b,h,g,p,it,u,v,*_=tr[t]
        z=(s,b,h,g,tuple(p),tuple(map(tuple,it))) if not i else (b,s,g,h,tuple(p),tuple(map(tuple,it)))
        if tr[t][-1] is not None:guard.watch(k,z,i,last)
        last=u
    actor.rng[j]=np.random.default_rng(c.seeds[j]+2-i)
    actor.rng[j].random(t0)
    count=sum(row[8]for row in tr[:t0])
    for t in range(t0,400):
        u=guard.plan(k,z,i,400-t,mode)
        if u is None:u=4
        v=actor.act(z,t,j)
        z,orders=step(k,z,*((v,u)if i else(u,v)))
        count+=orders
        guard.watch(k,z,i,u)
    return count

def conditions(tr):
    tester=cuts.Trigger()
    when={label:400 for label in cuts.LABELS}
    for t,line in enumerate(tr):
        if line[-1] is None:continue
        assert line[-1][0]==t
        for tag in tester.options(line[-1]):
            if when[tag]==400:when[tag]=t
    return when
def main():
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--saves',default='entry')
    p.add_argument('--names',nargs='+',default=['mosaic'])
    p.add_argument('--script',default='life')
    p.add_argument('--modes',nargs='+',type=int,default=[60,26])
    p.add_argument('--touch',action='store_true')
    p.add_argument('--only',nargs='+',default=cuts.LABELS)
    c=p.parse_args()
    if c.names==['mosaic']:c.names=MOSAIC
    if c.names==['oyster']:c.names=OYSTER
    if c.names==['warm']:c.names=WARM
    if c.names==['all']:c.names=WARM+MOSAIC
    if c.names==['bc']:c.names=BC
    if c.names==['scratch']:c.names=['scratch-0-64','scratch-1-96','scratch-2-32','scratch-2-96','wide-3-120','wide-4-104']
    if not c.touch:assert set(c.names)<=set(WARM+MOSAIC+OYSTER)
    totals=[];labels=['nominal']+list(c.only)
    guard=importlib.import_module(c.script).Guard
    k=kitchen(initial(public()[9],3))
    for name in c.names:
        f=D/c.saves/(name+'-xray-raw-0.json')
        data=read(f);c.seeds=data['seeds'];n=len(c.seeds)
        assert data['roles']==[0,1]
        tic=time.perf_counter();rows=[];entries=[]
        for i in (0,1):
            traces=read(f.with_suffix(f'.t{i}.json'))
            if not c.touch:actor=Quick(Fixed(name,[s+2-i for s in c.seeds],1-i),k)
            for j,tr in enumerate(traces):
                trigger=conditions(tr)
                baseline=sum(r[8]for r in tr)
                assert baseline==data['orders'][i*n+j]
                entry=[400]+[trigger[label]for label in c.only]
                entries.append(entry)
                if c.touch:continue
                m=[]
                for mode in c.modes:
                    results={400:baseline}
                    for t0 in set(entry)-{400}:
                        results[t0]=episode(k,actor,guard,mode,tr,i,j,t0,c)
                    m.append([results[t]for t in entry])
                rows.append(m)
        x=np.asarray(rows);a=np.asarray(entries)
        if c.touch:
            print(name,((a<400).sum(0)).tolist(),flush=True)
            totals.append(a)
        else:
            out=dict(labels=labels,seeds=c.seeds,takeover=entries,script=c.script,modes=c.modes,orders=rows)
            save(D/c.tag/(name+'.json'),out)
            print(name,round(time.perf_counter()-tic,1),x.sum(0).tolist(),flush=True)
            totals.append(x)
    if c.touch:
        a=np.vstack(totals)
        print('presence',dict(zip(labels,(a<400).sum(0).tolist())))
        return
    y=np.vstack(totals)
    for idx,label in enumerate(labels):
        out=y[:,:,idx]
        print(label,out.sum(0).tolist(),(out==0).sum(0).tolist(),(out>y[:,:,0]).sum(0).tolist(),(out<y[:,:,0]).sum(0).tolist())
if __name__=='__main__':main()

