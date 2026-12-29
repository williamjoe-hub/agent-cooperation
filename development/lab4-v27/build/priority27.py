"""Review the iteration sequence against common trajectories. Fixed gates chosen before this run."""
from phase27 import *
CHOICE={1:4,4:7,5:1,6:3,7:3,9:7}
SOURCES={1:['plaid:2400:0','lunar'],4:['wall:2700:1','crane4'],5:['sumac:2100:0','loop'],6:['oriel:1800:1','iris6'],7:['carrot:1200:0','pitch','cotton'],9:['scout:2700:1','zenith','pearl']}
def sweep(m,keys):
    for st in ('chalk','stove'):
        original=fork27.setup
        def patch(dll,m,names):
            r=original(dll,m,names)
            install(dll,m);return r
        fork27.setup=patch
        fork27.lib=lambda _:train27.lib(model(m))
        try:a=fork27.Roller(m,name=st)
        finally:fork27.setup=original
        d=openfile(m,st)
        g=a.group;y=a.base;n=len(y)
        assert np.array_equal(d['g'][:n],g)
        j=ticks(m,d,[CHOICE[m]])[0,:n]
        times=np.asarray((*BREAKS,400),'i')[j]
        for item in keys:
            name,*etc=item.split(':')
            cur=read(train27.ACT/name/'current.json')
            opts=[tuple(map(int,etc))]if etc else [(int(t),z)for t in cur['checkpoints'] if int(t)>0 for z in (0,1)]
            for at,z in opts:
                out=OUT/f'choice_{m}_{st}_{CHOICE[m]}_{name}_{at}_{z}.npz'
                if out.exists():continue
                q=a.test(name,at,times,z)
                assert q[:,2].sum()<16
                np.savez_compressed(out,y=y,d=q[:,0]-y,g=g,t=times,names=np.take(a.names,a.ids[:,1]),roles=a.ids[:,0],sha=cur['checkpoints'][str(at)])
                print(st,m,name,at,z,int((q[:,0]-y).sum()),flush=True)
def compare(m,cols=('mid','ppo','cold','pg','fresh','freshmid'),n=3):
    rec={}
    for st in ('chalk','stove'):
        prefix=f'choice_{m}_{st}_{CHOICE[m]}_'
        for out in OUT.glob(prefix+'*.npz'):
            k=out.stem[len(prefix):];r=rec.setdefault(k,{})
            with np.load(out) as q:
                d=q['d'];g=q['g'];y=q['y']
                for h in set(g):r[h]=int(d[g==h].sum())
                r['z']=r.get('z',0)+int(sum(d+y==0)-sum(y==0))
    ranks=[]
    for k,r in rec.items():
        if not all(h in r for h in cols):continue
        a=[r[h]for h in (*cols,'z')]
        score=sum(a[:2])+sum(a[2:4])*.67+sum(a[4:6])-max(0,a[6])*5
        ranks.append((round(score),k,a))
    prior=SOURCES[m][0].replace(':','_')
    print(m,len(ranks),*[x for x in ranks if x[1]==prior],*sorted([x for x in ranks if x[1]!=prior],reverse=True)[:n])
    return rec
if __name__=='__main__':
    guard(4670)
    for m in map(int,sys.argv[1:]):
        sweep(m,SOURCES[m]);compare(m)

