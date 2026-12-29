"""Branch on time or partner indicators in the same episodes. Local development only."""
from fork25 import *
from coachcoast25 import chart,activate,water,terrain
from anchor26 import names
class Shore(Roller):
    def __init__(self,j,name='wat',tag='base',sub=(0,64,96)):
        m=water.make(j)
        self.m=m;self.j=j
        self.dll=dll=lib('forkcoast')
        self.fn=dll.resume25
        self.fn.argtypes=[I]+[U]*6+[I];self.fn.restype=I
        self.names=actors=names(j)[:3]
        self.ids=ids=[]
        log=[];draws=[]
        for g,actor in enumerate(actors):
            p=path(tag,m,actor,name)
            doc=read(p);series=get(tag,m,actor,name)
            assert np.array_equal(series[:,:,10].sum(1),result(tag,m,actor,name))
            for i in [0,1]:
                for seed in doc['seeds']:
                    ids.append([i,g,400]);draws.append(np.random.default_rng(seed+2-i).random(400,dtype='d'))
            log.extend(series)
        self.ids=np.array(ids,np.int16)
        self.tr=np.ascontiguousarray(log,np.int16)
        self.uniforms=np.asarray(draws,'f')
        width=len(terrain(m)['grid'][0])
        self.side=self.tr[:,0,0]//4%width<width//2
        self.base=self.tr[:,:,10].sum(axis=1)
        self.early=np.minimum((self.tr[:,:,18]==0).argmax(axis=1)+1,400)
        self.early[self.tr[:,-1,18]==1]=400
        activate(dll,chart(j,sub)[1])
def assess(args):
    guard(args.guard)
    choices=[]
    for folder in args.models:
        steps=sorted(int(f.stem[3:])for f in (ACT/folder).glob('net*.npz'))
        choices+=[(folder,k)for k in steps if k>0 and (args.every or k==max(steps) or k>=.33*max(steps))]
    data=defaultdict(list);id=[];base=[];side=[]
    for j in args.js:
        r=Shore(j,args.study,args.tag)
        for model,at in choices:
            stats=r.test(model,at,args.at)
            data[model+'.'+str(at)].extend(stats[:,0].tolist())
        id.extend([j]*len(r.base));base.extend(r.base.tolist());side.extend(r.side.tolist())
        print('scanned',j,len(r.ids),round(np.mean(r.base),3),flush=True)
    res=dict(base=base,side=side,layout=id,scores=data,params=vars(args))
    save(D/'forks'/('bay_'+args.prefix+'.json'),res)
    show(res)
def show(res):
    side=np.array(res['side']);base=np.array(res['base']);js=np.array(res['layout'])
    data={k:np.array(v)-base for k,v in res['scores'].items()}
    for mask in (side,~side,np.ones(len(side),bool)):
        print('baseline',round(float(base[mask].mean()),2),'episodes',sum(mask),'zero',sum(base[mask]==0))
        for name in sorted(data,key=lambda x:-data[x][mask].mean())[:5]:
            y=data[name]
            print(name,round(y[mask].mean(),3),sum(y[mask]>0),sum(y[mask]<0),sum((base+y)[mask]==0),'by map',*[round(y[mask&(js==j)].mean(),2)for j in sorted(set(js))],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('prefix');ap.add_argument('models',nargs='+')
    ap.add_argument('--js',nargs='+',type=int,default=range(24,32));ap.add_argument('--at',type=int,default=14)
    ap.add_argument('--guard',type=int,default=3450);ap.add_argument('--study',default='wat')
    ap.add_argument('--tag',default='base');ap.add_argument('--every',action='store_true')
    a=ap.parse_args();a.js=list(a.js);assess(a)
