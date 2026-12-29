"""Replay trajectories. Verify routing from the observations before applying it to live interactions."""
from fitstyle24 import stream,style
from lab24 import *
from dynamics import initial
from core import kitchen
import sense24,tracker24,argparse
def extract(job):
    m,folder,n=job
    k=kitchen(initial(public()[m],1));bank=sense24.load(D/'sense24.npz')
    data=[]
    path=D/'features'/f'tr_{folder}'/f'{m}.npy'
    for p in sorted((D/'records'/folder).glob(f'{m}_*.npz')):
        name=p.stem.split('_',1)[1];label=style(name);g=8 if folder=="actors" else 7 if not label else label+2
        with np.load(p)as f:pa=f['z']
        for i,row in enumerate(pa):
            for j,tape in enumerate(row[:n]):
                r=sense24.Style(bank);l=tracker24.Trace()
                for t,(z,u)in enumerate(stream(tape,i,len(k.pots))):
                    l.watch(k,z,i,r)
                    r.update(k,z,i);r.sent(u)
                    if t not in (10,16,22,32,40,48,66,104,146,217,327,384):continue
                    data.append([m,g,i,j,t,l.fit.n,l.estimate(r,0),l.estimate(r,1),*l.fit.cum,*r.loss,*r.prob,*r.features(k)])
    path.parent.mkdir(exist_ok=True,parents=True)
    np.save(path,np.array(data,'f'))
    print(m,len(data),flush=True)
def report(folder):
    d=np.concatenate([np.load(p) for p in sorted((D/'features'/f'tr_{folder}').glob('*.npy'))])
    for t in np.unique(d[:,4]):
        z=d[d[:,4]==t]
        print(t,len(z),*(round(float(np.mean(z[:,1]==z[:,i])),3)for i in (6,7)))
        if t in (32,104,384):
            for i in (6,7):
                order=(7,3,4,5,6,-1)
                print([[np.count_nonzero((z[:,1]==a)&(z[:,i]==b))for b in order]for a in order[:-1]])
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('maps',nargs='*',type=int)
    q.add_argument('--jobs',type=int,default=1);q.add_argument('--n',type=int,default=3);q.add_argument('--folder',default='base')
    c=q.parse_args()
    if c.maps:
        jobs=[(m,c.folder,c.n)for m in c.maps]
        if c.jobs==1:list(map(extract,jobs))
        else:
            with ProcessPoolExecutor(c.jobs)as pool:list(pool.map(extract,jobs))
    report(c.folder)

