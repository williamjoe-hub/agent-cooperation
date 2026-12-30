"""Compare additive expert mixtures on a common observed prefix, alternating both seats."""
from pierfleet30 import *
from functools import lru_cache
import hashlib
@lru_cache(1)
def host():
    import ctypes as c
    d=c.CDLL(str(P/'duohost30.dll'))
    I=c.c_int;U=c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
        ('build_routes',[U],I),('local30',[U,I,U,U,U,U,U,U],I),('replay30',[U,I]+[U]*5+[I,I,U],I)]:
        fn=getattr(d,name);fn.argtypes=args;fn.restype=ret
    return d
@lru_cache(24)
def load(key):
    name=key.rstrip('0123456789');tick=key[len(name):];root=HOME/'nets'/name
    f=root/f'net{tick}.npz'
    assert sha(f)==read(root/'current.json')['checkpoints'][tick]
    with np.load(f)as w:
        n=len(w['A'])
        assert n in (1088,1408,1920)
        return n,np.concatenate([w[k].ravel()for k in 'AaBbCc'])
def make(setting):
    out=[np.array([len(setting)],'f')]
    for key,a,b in setting:
        n,w=load(key)
        out.append(np.array([n,a,b],'f'));out.append(w)
    return np.concatenate(out)
def spec(left,right,opt):
    a,b=opt/100.,opt/100.
    if opt==101:a,b=0.,1.
    if opt==102:a,b=1.,0.
    if opt==103:a,b=.25,.75
    if opt==104:a,b=.75,.25
    return [(left,1.-a,1.-b),(right,a,b)]
def run(a):
    budget(a.guard)
    d=host()
    models={}
    for pair in a.pairs:
        x,y=pair.split('-')
        for mix in a.ratio:
            tag=pair+'r'+str(mix);model=make(spec(x,y,mix))
            models[tag]=(model,hashlib.sha256(model).hexdigest())
    rows=collections.defaultdict(list)
    source=a.source
    for pool in ('dev','survey2'):
        count=40 if pool=='dev'else 48
        for r in range(count):
            family=[4,2,1,0,3][r%5]if pool=='dev'else[1,2,4,0][r%4]
            if family not in a.families:continue
            box=HOME/'studies'/'duets'/pool/source
            box.mkdir(parents=True,exist_ok=True)
            dataset=None
            for label,(net,checksum)in models.items():
                f=box/f'{r}_{label}_{a.mix}.npz'
                if not f.exists():
                    if dataset is None:dataset=prefix(d,pool,source,r,0)
                    if dataset is None:raise ValueError((pool,r,source))
                    g,ids,u,hz,b,y=dataset
                    out=np.zeros((len(b),6),'i2')
                    v=d.replay30(g.ctypes.data,len(b),ids.ctypes.data,u.ctypes.data,hz.ctypes.data,net.ctypes.data,out.ctypes.data,-1,a.mix,None)
                    assert 0<=v<max(7,len(b)//4),(pool,r,v)
                    np.savez_compressed(f,sha=checksum,real=y,base=b,ids=ids,result=out)
                else:
                    with np.load(f)as data:
                        assert data['sha']==checksum
                        b,ids,out=(data[z] for z in ('base','ids','result'))
                s=out[:,0]
                rows[family,label,a.mix,pool].append([len(s),int((s-b).sum()),int((s==0).sum()-(b==0).sum()),int(out[:,1].sum()),
                          int((s-b)[ids[:,0]==0].sum()),int((s-b)[ids[:,0]==1].sum())])
            print('done',pool,r,'tested',len(models),flush=True)
        for key,data in sorted(rows.items()):
            if key[3]!=pool:continue
            n,gain,zeros,hit,left,right=np.sum(data,axis=0)
            print(*key,'n',n,'gain %+d'%gain,'zeros %+d'%zeros,'jam %.1f'%(hit/n),'roles',left,right,'map',[x[1] for x in data],flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('source');q.add_argument('pairs',nargs='+')
    q.add_argument('--ratio',type=int,nargs='+',default=[33,66,101,102])
    q.add_argument('--families',nargs='+',type=int,required=True)
    q.add_argument('--mix',type=int,default=1)
    q.add_argument('--guard',type=int,default=3100);run(q.parse_args())

