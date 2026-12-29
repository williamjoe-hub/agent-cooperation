"""Matched branch sweeps across the development set for eligible partner states."""
from testlearn27 import *
from observe27 import openfile,predict,bank,TICKS,OUT
from select27 import Contest
from signpost27 import call
OPTIONS={
    1:['cable:2700:0','cable:3600:0','jewel1:75:4','jewel1:75:1','clove:2640:1'],
    3:['citrus:2025:0','citrus:3375:0'],
    4:['angle:3375:0','jewel4:225:4','mocha:2310:1'],
    5:['wok:3150:0','crane:2310:0','crane:3630:0','crane:2970:0'],
    6:['river:2700:0','river:3375:1','jewel6:225:4','jewel6:375:0','harp:0:0','harp:3300:1'],
    7:['solace:2925:0','solace:3600:1','peach:1650:0','jewel7:225:1','jewel7:300:4','jewel7:525:4','token:3300:0'],
    9:['logan:3600:1','logan:3375:1','viola:3150:1','jewel9:525:1','copper:3630:1']}
MID=(21,29,38,52)
def timed(m,d,vs=range(1,10)):
    f=d['f'];x=d['x'];q=d['q']
    new=predict(x,bank(D27/'listen27.npz'))
    out=np.full((len(vs),len(f)),400,'i')
    for ix in range(len(f)):
        for t in MID:
            j=TICKS.index(t)
            if f[ix,j,3]:continue
            for r,v in enumerate(vs):
                if out[r,ix]<400:continue
                if call(m,t,q[ix,j],new[ix,j],f[ix,j,1],f[ix,j,2],v):
                    out[r,ix]=t
    return out
def cached(m,study,model):
    return OUT/('score%d_%s_%s.npz'%(m,study,model.replace(':','_')))
def collect(m,study,models):
    d=openfile(m,study)
    a=fork27.Roller(m,name=study)
    b=Contest(m,study)if any(j.startswith('jewel')for j in models)else None
    g=a.group;y=a.base;n=len(y)
    assert np.array_equal(d['g'][:n],g)
    if b:assert np.array_equal(y,b.orders)
    for model in models:
        out=cached(m,study,model)
        if out.exists():continue
        name,at,z=model.split(':');at=int(at);z=int(z)
        score=[]
        if not (train27.ACT/name/f'net{at}.npz').exists():continue
        for t in MID:
            if name.startswith('jewel'):s=b.evaluate(name,at,z,t)[0][:,0]
            else:s=a.test(name,at,t,z)[:,0]
            score.append(s)
        score=np.array(score+[y])
        np.savez_compressed(out,y=y,g=g,score=score,roles=a.ids[:,0],names=np.take(a.names,a.ids[:,1]))
        print(model,study,(score-y).sum(1)[:-1],flush=True)
if __name__=='__main__':
    guard(3850)
    for m in map(int,sys.argv[1:]):
        for st in ('stove','chalk'):collect(m,st,OPTIONS[m])

def policy(m,st):
    d=openfile(m,st)
    gates=timed(m,d)
    prob=predict(d['x'],bank(D27/'listen27.npz'))
    ys={};n=0
    for model in OPTIONS[m]:
        out=cached(m,st,model)
        if out.exists():
            with np.load(out)as a:
                y=a['y'];n=len(y)
                ys[model]=a['score']-y
    return d,gates,prob,n,ys
def show(m,vs=(1,2,4),cols=('mid','ppo','cold','pg','hand','fresh','freshmid'),verbose=1):
    data=[policy(m,g)for g in ('chalk','stove')]
    rec={}
    for d,gates,prob,n,ys in data:
        for net,vals in ys.items():
            for v in vs:
                key=net+'/'+str(v);out=rec.setdefault(key,{})
                ind=np.searchsorted(MID,gates[v-1,:n])
                d1=vals[ind,np.arange(n)]
                for g in set(d['g']):
                    if g in cols:out[g]=int(d1[d['g'][:n]==g].sum())
                    else:out[g]=int(sum(gates[v-1,d['g']==g]<400))
    for key,row in rec.items():
        print(m,key,*(row.get(g,'-')for g in cols),row.get('bc',0),row.get('rule',0))

