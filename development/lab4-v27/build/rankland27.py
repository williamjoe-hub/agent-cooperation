from lab27 import *
from collections import defaultdict
def gather(study,cfg=1,t=21):
    j=ROOT/'replay'/study
    f=j/f'aggregate_{t}_{cfg}.json'
    cache=read(f)if f.exists()else {}
    for p in j.glob(f'*_{t}_{cfg}.npz'):
        if p.stem in cache:continue
        idx,net,at,_,_=p.stem.split('_')
        with np.load(p)as z:
            base=z['base'];cand=z['stats'][:,0]
            d=cand-base;dr=(cand==0).astype(int)-(base==0);bad=(cand<3).astype(int)-(base<3)
            row=[int(idx),net,int(at),int(z['family']),len(cand),int(d.sum()),int(dr.sum()),int(bad.sum()),[int(d[z['pos'][:,1]==i].sum())for i in range(len(z['actors']))]]
            cache[p.stem]=row
    save(f,cache);return cache.values()
def scores(study,cfg=1,t=21,n=4):
    rows=defaultdict(list)
    for i,net,at,f,k,g,z,b,a in gather(study,cfg,t):
        rows[f,net,at].append([i,k,g,z,b]+a)
    for f in sorted({w[0]for w in rows}):
        vals=[]
        for (fd,net,at),r in rows.items():
            if fd!=f or not at:continue
            arr=np.array(r);v=arr.sum(0)
            vals.append((round(float(v[2]/v[1]),3),net+str(at),len(arr),int((arr[:,2]>0).sum()),*map(int,v[3:])))
        print(study,f,*sorted(vals,reverse=True)[:n],flush=True)
if __name__=='__main__':
    scores('landdev');scores('fielddev')
