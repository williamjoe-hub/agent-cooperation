from junction26 import *
def model(table):
    name,epoch=table.split('_')
    with np.load(ACT/name/f'net{epoch}.npz',allow_pickle=False)as f:
        return joined(f[k]for k in 'AaBbCc')
def pick(d,j,profile):
    X=d['A'];steps=np.array(TICKS)
    rate=.12;offset=.25
    warm=fronts(X,j,d['active'],20,rate,offset,2.5,.56,2,4)
    if profile in (1,2,3):warm=fronts(X,j,d['active'],20,rate,offset,3.,.44,2,4)
    if profile in (4,5,6):warm=fronts(X,j,d['active'],20,.12,.25,5.,.25,1,4)
    if profile==11:return ladder(warm,d,j,0,20,.58,1,76)
    if profile==0:
        return ladder(warm,d,j,0,24,.58,1,76)
    if profile in (1,4):
        return ladder(warm,d,j,0,20,.65,1,76)
    if profile in (2,5):return ladder(warm,d,j,0,20,.82,2,60)
    if profile==7:return np.where(warm,1,0)
    if profile==8:return np.where(warm,1,np.where((j[:,:,1]>.6)&(j[:,:,2]<.2)&(steps>=16)&(steps<=48),2,0))
    if profile==9:return np.where(warm,1,np.where((j[:,:,1]>.6)&(j[:,:,2]<.2)&(steps>=12)&(steps<=48),2,0))
    return ladder(warm,d,j,0,20,.65,2,76)
class Joint:
    def __init__(self):
        self.o=o=Roller(9,'bash26')
        self.d=data()
        self.p=np.load(W/'fit'/'copper_decision.npz')
        assert np.array_equal(o.group,self.d['h'][:len(o.group)])
    def run(self,a):
        o=self.o
        weights=joined(model(n)for n in (a.joint,a.slow,a.bc))
        y=self.d['y'][:len(o.ids)]
        for profile in a.profile:
            frame=pick(self.d,self.p[a.pred],profile)
            hit=frame[:len(y)]
            init=(hit>0).argmax(1)
            active=hit[np.arange(len(y)),init]
            start=np.where(active>0,np.array(TICKS)[init],400)
            if profile==20:start[:]=20;active=np.where(y==0,1,2)
            if profile==21:start[:]=20;active=np.where(y==0,2,1)
            if profile==22:start[:]=20;active=np.where(y==1,2,1)
            if profile==23:start[:]=20;active=np.where(y==1,1,2)
            ids=o.ids.copy();ids[:,2]=np.maximum(o.early,start)+500*(active==2)
            for flag in a.flags:
                if available()<4200:guard(4200)
                v=np.zeros((len(y),6),np.int16)
                ans=o.fn(len(y),ids.ctypes.data,o.uniforms.ctypes.data,o.tr.ctypes.data,weights.ctypes.data,v.ctypes.data,None,flag)
                assert ans>=0,ans
                delta=v[:,0]-o.base
                gains=np.round([delta[y==q].mean()for q in range(3)],4)
                print('blend',a.joint,a.slow,a.pred,profile,flag,'delta',round(delta.mean(),4),'split',gains,'zeros',int((v[:,0]==0).sum()),'changed',int((active>0).sum()),'reported BC/rule flags',[(frame[self.d['y']==j]>0).any(1).sum().item()for j in (3,4)],flush=True)
                if a.save:
                    directory=W/'blend';directory.mkdir(exist_ok=True)
                    np.savez_compressed(directory/f'{a.joint}_{a.slow}_{a.bc}_{a.pred}_{profile}_{flag}.npz',v=v,active=active,start=start,group=o.group,base=o.base,y=y)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--joint',default='granary_1100');p.add_argument('--slow',default='basilica_1200');p.add_argument('--bc',default='clove_1500')
    p.add_argument('--profile',type=int,nargs='+',default=[1,4,8])
    p.add_argument('--flags',type=int,nargs='+',default=[0,1,2,3,5,10,20,60,100,200,300])
    p.add_argument('--save',action='store_true');p.add_argument('--pred',default='cv')
    a=p.parse_args()
    guard(4200);Joint().run(a)


