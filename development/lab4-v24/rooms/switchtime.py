"""Fast frozen-prefix sensitivity analysis. Real policy decisions always use the normal agent."""
from rapid import *
import importlib

def run(k,a,name,script,mode,t0,i,start,seeds):
    actor=Quick(Fixed(name,[s+2-i for s in seeds],1-i),k)
    module=importlib.import_module(script)
    out=[]
    for j,tr in enumerate(start):
        last=4
        guard=module.Guard()
        actor.rng[j].random(t0)
        for t,line in enumerate(tr):
            s,b,h,g,p,it,u,v,*_=line
            z=(s,b,h,g,tuple(p),tuple(map(tuple,it)))if i==0 else (b,s,g,h,tuple(p),tuple(map(tuple,it)))
            if t==t0:break
            guard.watch(k,z,i,last)
            last=u
        count=sum(row[8]for row in tr[:t0])
        for t in range(t0,400):
            guard.watch(k,z,i,last)
            u=guard.plan(k,z,i,400-t,mode)
            if u is None:u=4
            v=actor.act(z,t,j)
            z,n=step(k,z,*((v,u)if i else(u,v)))
            last=u;count+=n
        out.append(count)
    return out
def main():
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--saves',default='gallery')
    p.add_argument('--prefix',default='delta');p.add_argument('--modes',nargs='+',default=['sweep_48'])
    p.add_argument('--cut',type=int,nargs='+',default=[0,5,9,13,17,22,28,35,45,60,90])
    p.add_argument('--names',nargs='+',default=list(WARM))
    c=p.parse_args()
    assert set(c.names)<=set(WARM)
    k=kitchen(initial(public()[9],2))
    totals=[]
    for name in c.names:
        tic=time.perf_counter()
        source=D/c.saves/(name+'-'+c.prefix+'.json')
        obj=read(source);seeds=obj['seeds']
        traces=[read(source.with_suffix(f'.t{i}.json'))for i in (0,1)]
        rows=[obj['orders']];labels=[c.prefix]
        for item in c.modes:
            script,mode=item.split('_')
            for t in c.cut:
                labels.append(item+'@'+str(t))
                r=[]
                for i in (0,1):r+=run(k,c,name,script,int(mode),t,i,traces[i],seeds)
                rows.append(r)
        save(D/c.tag/(name+'.json'),dict(labels=labels,seeds=seeds,orders=rows))
        a=np.array(rows)
        totals.append(a)
        print(name,a.sum(1).tolist(),round(time.perf_counter()-tic,1),flush=True)
    a=np.hstack(totals)
    print('labels',labels)
    print('orders',a.sum(1).tolist())
    print('zeros',(a==0).sum(1).tolist())
if __name__=='__main__':main()
