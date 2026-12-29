"""Counterfactual replays of policy choices after the opening minutes."""
from scan27 import *
from permit27 import gate
BREAKS=TICKS[2:]
PICKS={
 1:['plaid:600:0','plaid:2400:0'],
 4:['wall:2700:1'],
 5:['sumac:2100:0'],
 6:['oriel:900:0','oriel:1800:1'],
 7:['carrot:2700:0','carrot:1200:0'],
 9:['scout:3300:1','scout:2700:1']}
MODES=[1,2,3,4,5,6,7,8,9,10]
def ticks(m,d,modes=MODES):
    f=d['f'];x=d['x'];q=d['q']
    new=predict(x,bank(D27/'listen27.npz'))
    out=np.full((len(modes),len(f)),len(BREAKS),'i')
    for ix in range(len(f)):
        for j,t in enumerate(BREAKS,start=2):
            if f[ix,j,3]:continue
            for r,v in enumerate(modes):
                if out[r,ix]<len(BREAKS):continue
                if gate(m,t,q[ix,j],new[ix,j],f[ix,j,1],f[ix,j,2],v):
                    out[r,ix]=j-2
    return out
def cache(m,s,key):return OUT/f"phase{m}_{s}_{key.replace(':','_')}.npz"
def run(m,keys,study):
    original=fork27.setup
    def patch(dll,m,names):
        r=original(dll,m,names)
        install(dll,m);return r
    fork27.setup=patch
    fork27.lib=lambda _:train27.lib(model(m))
    try:a=fork27.Roller(m,name=study)
    finally:fork27.setup=original
    d=openfile(m,study)
    g=a.group;y=a.base;n=len(y)
    assert np.array_equal(d['g'][:n],g)
    for key in keys:
        out=cache(m,study,key)
        if out.exists():continue
        net,at,z=key.split(':')
        h=sha(train27.ACT/net/f'net{at}.npz')
        result=[]
        for t in BREAKS:
            b=a.test(net,int(at),t,int(z))
            assert b[:,2].sum()<16
            result.append(b[:,0])
        result=np.stack(result+[y])
        np.savez_compressed(out,scores=result,y=y,g=g,roles=a.ids[:,0],names=np.take(a.names,a.ids[:,1]),sha=h)
        print(m,key,study,(result-y).sum(1).tolist(),flush=True)
def rank(m,keys=None,vs=MODES,top=5,each=False):
    rec={}
    for st in ('chalk','stove'):
        d=openfile(m,st);ix=ticks(m,d,vs)
        for key in keys or PICKS[m]:
            out=cache(m,st,key)
            if not out.exists():continue
            with np.load(out) as o:y=o['y'];s=o['scores'];g=o['g']
            n=len(y)
            for mode,i in zip(vs,ix):
                name=key+'/'+str(mode)
                r=rec.setdefault(name,{})
                change=s[i[:n],np.arange(n)]-y
                for h in set(g):
                    r[h]=int(change[g==h].sum())
                for h in ('rule','bc'):
                    if h in d['g']:r[h]=int(sum(i[d['g']==h]<len(BREAKS)))
                r['zero']=r.get('zero',0)+int(sum(change+y==0)-sum(y==0))
    cols=('mid','ppo','cold','pg','fresh','freshmid','zero','bc','rule')
    order=[]
    for key,r in rec.items():
        if not all(h in r for h in cols):continue
        vals=[r[a]for a in cols]
        u=vals[0]+1.3*vals[1]+.67*vals[2]+.65*vals[3]+sum(vals[4:6])-max(0,vals[6])*5-vals[7]-3*vals[8]
        order.append((round(u),key,vals))
    if each:
        for k in keys or PICKS[m]:
            print(m,*[j for j in sorted(order,reverse=True) if j[1].startswith(k+'/')][:top])
    else:print(m,*sorted(order,reverse=True)[:top])
    return rec
if __name__=='__main__':
    guard(4310)
    m=int(sys.argv[1])
    keys=sys.argv[2:]or PICKS[m]
    for study in ('stove','chalk'):run(m,keys,study)
    rank(m,keys,top=3,each=True)

