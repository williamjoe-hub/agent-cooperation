"""Create diverse learning partners on unseen layouts. Three disjoint splits by geometry."""
from common29 import *
from relaymates import terrain,Member,rl,gym24,demo,imitate
from population29 import Specialist
import argparse
def signature(g):
    a=np.array([list(row) for row in g])
    return min(str(v.shape)+''.join(v.ravel()) for s in (a,a[::-1])for v in (np.rot90(s,i)for i in range(4)))
def init():
    excluded={signature(r['grid']) for r in public()}
    for f in (R27/'logs').glob('*-locked.json'):
        for s in read(f)['maps']:excluded.add(signature(s['grid']))
    for root in (D26/'partners',OLDB/'partners'):
        for f in root.glob('*/done.json'):
            data=read(f).get('spec',{})
            if 'grid' in data:excluded.add(signature(data['grid']))
    plan=[]
    for label,amount,base in [('train',160,5260),('dev',40,7740),('audit',40,9270)]:
        j=0
        for i in range(amount):
            f=[4,2,1,0,3][i%5]
            while True:
                m=base+5*j+f;j+=1
                spec=terrain(m)
                key=signature(spec['grid'])
                if key not in excluded:break
            excluded.add(key)
            style=(i*11+i//5*2+(0 if label=='train'else 1 if label=='dev'else 4))%7
            plan.append(dict(split=label,m=m,family=spec['family'],style=style,grid=spec['map_hash']))
    return plan
def target(m):return BUILD/'worlds'/str(m)
PROFILES=[
 # pretraining demos, count, width, steps, gamma, individual credit, exploration, lr
 (17,14,56,128,.993,.47,.018,.00158),
 (10,14,64,144,.995,.66,.017,.00164),
 (7,12,64,192,.989,.82,.021,.00193),
 (26,14,64,128,.992,.34,.015,.00142),
 (14,16,48,128,.995,.64,.018,.00154),
 (5,12,48,160,.991,.72,.019,.00177),
 (19,12,80,144,.993,.63,.016,.0014)]
def train(row):
    k=row['style'];m=row['m']
    pre,n,width,steps,gamma,ind,ent,lr=PROFILES[k]
    cfg=dict(map=m,replicate=k,seed=9471503+m*31019+k*3911,n=n,steps=steps,width=width,epochs=3,
             gamma=gamma,shape=.017 if k%2==0 else .01,individual=ind,entropy=ent,fill=.145,serve=.18,
             lr=lr,mb=1060,pretrain=pre,role=.5 if k%2==1 else .25)
    cfg['lambda']=.954
    src=memo([BUILD/'population29.py',Path(__file__),D26/'relaymates.py',*[D26/'coach'/n for n in ('gym24.py','ppo24.py','gym24.cpp','coach24.cpp')]])
    spec=terrain(m);assert spec['map_hash']==row['grid']
    folder=target(m)
    if (folder/'done.json').exists():
        d=read(folder/'done.json');assert d['code']==src and d['config']==cfg and d['spec']==spec;return
    budget(2650)
    start=time.perf_counter()
    fn=gym24.features
    gym24.features=lambda grid:[j for j in fn(grid)if j%26!=11]
    g=rl.gym(spec,n);gym24.features=fn
    t=(Specialist if k in (2,5)else Member if k in (0,3,4)else rl.Trainer)(g,cfg)
    folder.mkdir(exist_ok=True,parents=True)
    x,y,stats=demo(g,100+k,cfg['seed'],n)
    acc=imitate(t,x,y,pre)
    del x,y
    saved={};history=[]
    for epoch in range(steps+1):
        if epoch:
            if epoch%24==0:budget(2520)
            t.batch(epoch-1);history.append(t.update(epoch-1))
        if epoch in (0,steps//4,steps//2,steps):
            name=folder/f'net{epoch}.npz';t.output(name);saved[epoch]=sha(name)
    d=dict(config=cfg,spec=spec,split=row['split'],code=src,history=history,accuracy=acc,demonstration=stats,
           steps=steps*400*n,checkpoints=saved,seconds=round(time.perf_counter()-start,2))
    save(folder/'done.json',d)
    print(row['split'],m,k,row['family'],steps,round(np.mean([z['mean']for z in history[-16:]]),3),d['seconds'],flush=True)
if __name__=='__main__':
    plan=BUILD/'layouts.json'
    if sys.argv[1]=='init':
        assert not plan.exists()
        save(plan,init())
    else:
        order=read(plan)
        start,end,stride=map(int,sys.argv[1:4])
        for i in range(start,end,stride):
            train(order[i])

