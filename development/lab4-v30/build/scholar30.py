"""Train an independent mixture of imitators for the counterfactual task curriculum."""
from setup30 import *
import argparse
import spot29
sys.path.insert(0,str(TOP/'lab4-v24/build'))
import hold24,train6,partner6,inspect
DEST=HOME/'scholars'
def configuration(j):
    return dict(teacher=f'local-{j}',width=[80,48],epochs=[16,18,20][j%3],
        nav=('pose','distance')[j%2],seed=55179948+41279*j,
        explore=[.072,.149,.078,.139,.045,.179,.051,.106,.102,.14,.055,.107][j%12],
        expert=[.95,.85,.55,.2,.33,.65,.05,.82,.7,.38,.46,.09][j%12],
        noise=[.025,.035,.043,.029,.032,.020,.019,.045,.039,.058,.025,.043][j%12],
        episodes=7,temperature=[.94,.86,1.05,.93][j%4])
def maps(j):
    train=[e for e in read(BUILD/'layouts.json')if e['split']=='train']
    extra=[spot29.terrain(e['m']) for e in np.random.default_rng(93940+j).choice(train,size=12,replace=False)]
    assert all(a['map_hash']in {e['grid']for e in train} for a in extra)
    return public()+extra
def fit(j,guard):
    c=configuration(j);root=DEST/str(j)
    if (root/'trained.json').exists():
        assert read(root/'trained.json')['sha']==sha(root/'agent.npz')
        return
    budget(guard)
    root.mkdir(exist_ok=True,parents=True)
    boards=maps(j)
    seed=c['seed'];rng=np.random.default_rng(seed)
    demos=c['episodes']
    n=len(boards)*demos*400*2
    x=np.empty((n,118),'f');menu=np.empty((n,22),'i1')
    labels=np.empty(n,'i')
    q=0;summary=[];start=time.perf_counter()
    print('begin',j,'observations',n,c['nav'],flush=True)
    for r,a in enumerate(boards):
        for l in range(demos):
            key=seed+523*r+l
            o=train6.initial(a,key)
            if l%2:o['players'].reverse()
            k=train6.kitchen(o);z=train6.encode(k,o)
            role=int(rng.integers(0,2))
            force=rng.random()<c['expert']
            turn=int(rng.integers(0,3))
            ctrl=train6.Controller(int(rng.integers(0,6)),True,rng.random()<.85,key)
            alter=rng.uniform()<=.52
            orders=0
            for t in range(400):
                plan=ctrl.pair(train6.decode(k,z,t))
                quick=[train6.predict(k,z,i,turn)for i in (0,1)]
                act=list(plan if force else quick)
                for i in (0,1):
                    x[q],menu[q]=train6.encode_menu(k,z,i,t,c['nav'])
                    labels[q]=act[i];q+=1
                if alter:act[role]=(quick if force else plan)[role]
                for i in (0,1):
                    if rng.random()<c['explore']:act[i]=int(rng.integers(6))
                z,b=train6.step(k,z,*act)
                orders+=b
            summary.append([r,key,role,int(force),int(alter),turn,orders])
    assert n==q
    w,trace=train6.train(x,menu,labels,c)
    assert all(np.isfinite(v).all()for v in w)
    f=root/'agent.npz'
    np.savez_compressed(f,**dict(zip('AaBbCc',w)))
    save(root/'trained.json',dict(config=c,sha=sha(f),n=q,maps=[a['map_hash']for a in boards],episodes=summary,
            epoch=trace,total=time.perf_counter()-start,code=memo(list(map(Path,(__file__,train6.__file__,partner6.__file__,inspect.getsourcefile(train6.Controller),inspect.getsourcefile(train6.predict)))))))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id',type=int,nargs='+');p.add_argument('--guard',type=int,default=1920)
    a=p.parse_args()
    for j in a.id:fit(j,a.guard)

