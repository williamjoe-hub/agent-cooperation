"""Learn a partner selector from the likelihood of visible transitions, plus service statistics."""
from rollinfo25 import *
from looktrain26 import pad
from arrival25 import bank,predict,Arrival
from track25 import Track
from signal26 import TICKS,Signal,vector
from comparelook26 import GROUPS
DEST=D/'signals';DEST.mkdir(exist_ok=True)
MAPS=[0,1,3,4,5,6,7,9]
def gridactors(m):
    return ['live0-32','live2-64','live3-32','live5-128','pg24_1','pg24_3','pg24_6','pg24_8']
def create(m):
    target=DEST/f'grid{m}.npz'
    if target.exists():return target
    board=np.asarray(initial(public()[m],63)['objects']).ravel()
    l=len(board)
    models=[];sources={}
    for name in gridactors(m):
        f=file(m,name);sources[name]=sha(f)
        a=pad(f,l)
        i=l*26*96
        W,x,U,y,V,z=np.split(a,[i,i+96,i+96+96*96,i+192+96*96,i+192+96*96+96*6])
        W=W.reshape(-1,96)
        for c,v in enumerate(board):
            if v in (2,4,6,7,8):x+=W[26*c+{2:11,4:12,6:14,7:15,8:10}[v]]
        models.append([W,x,U.reshape(96,96),y[None],V.reshape(96,6),z[None]])
    weights=[np.stack(x)for x in zip(*models)]
    weights[0]=weights[0].transpose(1,0,2).copy()
    np.savez_compressed(target,**dict(zip('AaBbCc',weights)))
    save(target.with_suffix('.json'),dict(m=m,source=sha(__file__),actors=sources,output=sha(target)))
    return target
def rows(m):
    for kind,list0 in enumerate([deck('core',m),BC,deck('evolve',m),deck('meals',m),deck('cold',m)]):
        for n in list0:
            if path('atlas',m,n).exists():
                yield 'probe',n,kind,int(n in BC[:3] or n=='live64-96' or n in ['pg24_12','pg24_16','pg24_18','pg24_20'])
    for s,peers in GROUPS.items():
        for n in peers.split(','):yield s,n,2,2 if n.endswith('-0')else 3
def compute(m):
    target=DEST/f'set{m}.npz'
    if target.exists():return
    ensemble=create(m);template=D/'clues/moves.npz'
    k=kitchen(initial(public()[m],17))
    params=bank(B/'fit25_arrival10.npz')
    vals=[];idx=[];clips=[]
    for r,(s,n,cls,group) in enumerate(rows(m)):
        if available()<3900:guard(4620)
        data=get('atlas',m,n,s)
        clips.append([s,n,cls,group])
        for b,series in enumerate(data):
            i=int(b>=len(data)//2)
            w=Track();a=Arrival();p=Signal()
            z=(int(series[0,i]),int(series[0,1-i]),1,1,(23,)*len(k.pots),())
            for t,record in enumerate(series[:83]):
                assert z[i]==record[0]and z[2+i]==record[2]
                w.observe(k,z,i,t)
                a.watch(k,z,i,t,w.last)
                p.watch(k,z,i,t,w,template,ensemble)
                if t in TICKS:
                    proba=a.vote(k,z,i,t,m,params)
                    v=vector(p,m,t,w,proba)
                    vals.append(v)
                    idx.append([m,r,b,i,cls,group,t,min(w.bad),w.strong(6),w.dry,record[18]])
                w.last=int(record[6])
                z,_=step(k,z,int(record[6+i]),int(record[7-i]))
    np.savez_compressed(target,x=np.asarray(vals,'f'),index=np.asarray(idx,'i'))
    save(target.with_suffix('.json'),dict(m=m,episodes=clips,model=sha(ensemble),source=sha(__file__),signals=sha(D/'signal26.py')))
    print('observations',m,len(idx),flush=True)
def fit(x,y):
    g=np.random.default_rng(53771132)
    center=x.mean(0);gain=1/np.maximum(x.std(0),.025)
    u=np.clip((x-center)*gain,-4,4)
    params=[]
    for a,b in [(len(center),64),(64,32),(32,5)]:
        params.extend([(g.normal(size=(a,b))/np.sqrt(a)).astype('f'),np.zeros(b,'f')])
    mm=[np.zeros_like(v)for v in params];ss=[v.copy()for v in mm]
    step=0;history=[]
    for k in range(38):
        alpha=.0031*(1.-.86*k/38)
        order=g.permutation(len(x));acc=0
        for j in range(0,len(u),256):
            ix=order[j:j+256];v=u[ix].copy()
            v[g.random(v.shape)<.078]=0.
            v+=g.normal(0,.035,v.shape).astype('f')
            r=np.tanh(v@params[0]+params[1]);s=np.tanh(r@params[2]+params[3])
            t=s@params[4]+params[5];a=np.exp(t-t.max(axis=1,keepdims=True));z=a/a.sum(1,keepdims=True)
            target=y[ix];acc+=np.sum(z.argmax(1)==target)
            z[np.arange(len(ix)),target]-=.974
            z-=.026/5
            z*=np.take([1.65,2.4,1.,.9,1.],target)[:,None]/len(ix)
            ds=(z@params[4].T)*(1-s*s);dr=(ds@params[2].T)*(1-r*r)
            grad=[v.T@dr,dr.sum(0),r.T@ds,ds.sum(0),s.T@z,z.sum(0)]
            step+=1
            for w,mu,sq,a1 in zip(params,mm,ss,grad):
                mu*=.9;mu+=.1*a1;sq*=.999;sq+=.001*a1*a1
                w-=alpha*np.sqrt(1-.999**step)/(1-.9**step)*mu/(np.sqrt(sq)+.00001)
        history.append(round(float(acc/len(u)),5))
    return (center,gain,*params),history
def compile_all():
    sets=[dict(np.load(DEST/f'set{m}.npz'))for m in MAPS]
    x,idx=[np.concatenate([z[n]for z in sets])for n in ['x','index']]
    which=idx[:,5]==0
    p,logs=fit(x[which],idx[which,4])
    rules=DEST/'switch.npz'
    np.savez_compressed(rules,**dict(zip(('center','gain','A','a','B','b','C','c'),p)))
    save(rules.with_suffix('.json'),dict(script=sha(__file__),model=sha(rules),curve=logs,training=int(which.sum()),test=int((~which).sum())))
    q=predict(x,p)
    assert np.isfinite(q).all()
    for t in [15,29,52,82]:
        print('step',t)
        for name,mask in [('bc',(idx[:,5]==1)&(idx[:,4]==1)),('grid0',idx[:,5]==2),('gridP',idx[:,5]==3),('policy',(idx[:,5]==1)&(idx[:,4]==3))]:
            sel=mask&(idx[:,6]==t)
            print(name,sel.sum(),np.round(q[sel].mean(0),2),np.mean(q[sel,2]>.80).round(3))
if __name__=='__main__':
    guard(4520)
    if sys.argv[1]=='fit':compile_all()
    else:
        for key in sys.argv[1:]:compute(int(key))

