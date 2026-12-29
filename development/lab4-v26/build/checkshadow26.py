from lab25 import *
import bench25,argparse
from shadowdata26 import model,T,OUT
import branch26
def setup(versions):
    import chamber26,traffic26,port26
    old=traffic26.Forecast.pick_task
    init=chamber26.Room.select
    def ident(self,e,name,t):
        init(self,e,name,t)
        self.cook.branch_key=name
    chamber26.Room.select=ident
    def decide(self,z,t,p):
        name=getattr(self,'branch_key','')
        if name not in versions or not versions[name][1]:return old(self,z,t,p)
        path,level=versions[name];self.projected=True
        return branch26.process(self,z,t,p,path,level)
    traffic26.Forecast.pick_task=decide
    oldplay=chamber26.Room.play
    def play(self,e,o,prior):
        x=oldplay(self,e,o,prior)
        e.hits26=getattr(self.cook,'branches',0)
        e.debug26=getattr(e,'debug25',{})
        return x
    chamber26.Room.play=play
def launch(a):
    guard(a.guard)
    root=T/'studies'/a.study/'tray5'
    src=bench25.init_src('atlas');sys.path.insert(0,str(src))
    from submission import Agent
    sys.path.append(str(V));import hold24;sys.path[:0]=[str(src),str(D)]
    bench25.file=model
    def local(n,m,seeds,i):
        if n.startswith('bc_'):
            act=hold24.peer(n[3:]);act.reset(seeds,i)
            return act
        return bench25.Local(n,m,seeds,i)
    versions={k:(OUT/k/'paired'/f'q{ep}.npz',level)for k,ep,level in zip(['tonic','abacus','basil'],a.epochs,a.levels)}
    setup(versions)
    settings=dict(level=a.levels,epoch=a.epochs,branch=sha(D/'branch26.py'),source=sha(__file__),archive=archive(src))
    dst=OUT/'rooms'/a.study/a.run;dst.mkdir(exist_ok=True,parents=True)
    if (dst/'setup.json').exists():assert settings==read(dst/'setup.json')
    else:save(dst/'setup.json',settings)
    agent=Agent(src)
    for p in sorted(root.glob('9-*.json')):
        n=p.stem[2:];data=read(p)
        if n.startswith(('meteor_','balanced','patient','delivery')):continue
        if not n.startswith('bc_')and not model(9,n).exists():continue
        if (dst/p.name).exists():continue
        if available()<3600:guard(4500)
        r,_=bench25.run_one(agent,local,9,n,data['n'],data['seed'],False)
        assert r['seeds']==data['seeds']
        x=np.array(r['orders'])-data['orders'];used=np.array(r['hits'])[:,:,0]
        assert not np.any((used==0)&(x!=0)),(p.name,x,used)
        save(dst/p.name,r)
        print(a.run,n,int(x.sum()),int((used>0).sum()),int(used.sum()),flush=True)
    summary(a.study,a.run)
def summary(study,run):
    src=T/'studies'/study/'tray5';dst=OUT/'rooms'/study/run
    blocks=defaultdict(list)
    for p in sorted(dst.glob('9-*.json')):
        base=read(src/p.name);current=read(p)
        old=np.array(base['orders']).ravel();new=np.array(current['orders']).ravel();hits=np.array(current['hits']).reshape(-1,2)[:,0]
        for x,y,n,k in zip(old,new,hits,base['debug']):
            r=[x,y,n,n>0,y>x,y<x,x==0,y==0]
            blocks[k.get('kind','na')].append(r)
            blocks['all'].append(r)
    print(study,run,len(list(dst.glob('9-*.json'))))
    for key in ['tonic','abacus','basil','all']:
        if not blocks[key]:continue
        v=np.array(blocks[key]);print(key,len(v),*np.round(v[:,:2].mean(0),3),int((v[:,1]-v[:,0]).sum()),*v[:,2:].sum(0))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study');p.add_argument('run')
    p.add_argument('--levels',nargs=3,type=int,default=[6,7,6]);p.add_argument('--epochs',nargs=3,type=int,default=[7,9,7]);p.add_argument('--guard',type=int,default=4800)
    launch(p.parse_args())
