"""Measure causal family predictions on the actual openings of development games."""
from setup30 import *
from pair30 import sources
import argparse,collections
def predict(m,tag,pools,guard):
    budget(guard)
    root=src30('dory')
    sys.path[:0]=[str(root)]
    from track25 import Track
    from signal26 import Signal,TICKS,vector
    from arrival25 import Arrival,bank,predict
    from core import kitchen
    from dynamics import initial,step
    k=kitchen(initial(public()[m],1262))
    folder=HOME/'studies'/'ripe'
    folder.mkdir(exist_ok=True)
    results=[]
    for pool in pools:
        box=sources(pool,tag,m)
        for f in sorted(box.glob(f'{m}-*.npz')):
            target=folder/(tag+'_'+pool+'_'+f.name)
            data=read(f.with_suffix('.json'))
            assert data['cfg']['agent'].startswith(confirmTag)
            if target.is_file():
                with np.load(target)as out:items=out['y']
            else:
                with np.load(f)as file:hist=file['tr']
                items=np.zeros((*hist.shape[:2],len(TICKS),16),'f')
                for i,series in enumerate(hist):
                    for n,x in enumerate(series):
                        a=Arrival();w=Track();s=Signal()
                        pos=tuple(map(int,x[0,:2]));z=(pos if not i else pos[::-1])+(1,1,(23,23),())
                        for t,row in enumerate(x[:83]):
                            assert z[i]==row[0]and z[1-i]==row[1] and z[i+2]==row[2]
                            w.observe(k,z,i,t)
                            a.watch(k,z,i,t,w.last)
                            s.watch(k,z,i,t,w,root/'coast26_moves.npz',root/f'fit25_grid{m}.npz')
                            if t in TICKS:
                                p=a.vote(k,z,i,t,m,bank(root/'fit25_arrival10.npz'))
                                v=vector(s,m,t,w,p)
                                h=predict(v,bank(root/'listen27.npz'))
                                q=predict(v,bank(root/'fit25_switch.npz'))
                                items[i,n,TICKS.index(t)]=[*h,*q,min(w.bad),int(w.strong(6)),max(w.ll),row[18],row[19],w.moved]
                            u,b=map(int,row[6:8]);w.last=u
                            z,_=step(k,z,*((b,u) if i else (u,b)))
                np.savez_compressed(target,y=items)
            results.append((data['group'],items))
        print(pool,'ready',len(results),flush=True)
    for name in sorted({key for key,y in results}):
        y=np.vstack([q.reshape(-1,len(TICKS),16)for key,q in results if key==name])
        print(name,len(y),'mean',np.round(y[:,:,1].mean(0),2),'recall',np.round((y[:,:,1]>.7).mean(0),2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('m',type=int);p.add_argument('--tag',default='dory');p.add_argument('--pools',nargs='+',default=['chalk','rust','stove']);p.add_argument('--guard',type=int,default=2470)
    a=p.parse_args();confirmTag=confirm(a.tag)['archive']
    predict(a.m,a.tag,a.pools,a.guard)
