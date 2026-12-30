"""Supply and service response scores by side on the public 9x9 handoff."""
from supply29 import *
from peers28 import file as locator
def collect(study):
    labels=[];paths=[];ids=[];ticks=[];side=[];hist=[];draw=[];names=[];role=[]
    spec=terrain(8);w=len(spec['grid'][0])
    paths0=sorted((R27/'studies'/study/'base').glob('8-*.json'))
    for f in paths0:
        r=read(f);g=r['group'];name=r['name']
        if g in ('bc','rule'):continue
        actor=locator(8,name);assert sha(actor)==r['cfg']['peer']
        x=np.load(f.with_suffix('.npz'))['tr']
        for k in (0,1):
            for i,seed in enumerate(r['seeds']):
                b=x[k,i]
                ids.append([k,len(paths),400]);side.append(int(b[0,0]//4%w<w//2))
                labels.append(g);names.append(name);hist.append(b)
                draw.append(np.random.default_rng(seed+2-k).random(400))
        paths.append(actor)
    return config(spec,paths),np.array(ids,'i2'),np.array(hist,'i2'),np.array(draw,'f'),np.array(side,'i'),np.array(labels),np.array(names)
def work(a,st):
    dll=engine();kit,info,hz,u,side,g,names=collect(st)
    root=WORK/'studies/known8'/st;root.mkdir(exist_ok=True,parents=True)
    n=len(hz);base=hz[:,:,10].sum(1)
    activate(dll,kit)
    op=np.where(hz[:,-1,18],400,np.argmax(hz[:,:,18]==0,1)+1)
    first=root/'board.npz'
    if not first.is_file():np.savez_compressed(first,base=base,g=g,names=names,side=side,op=op)
    end=np.empty((n,6),'i2')
    for name in a.nets:
        data=read(BUILD/'nets'/name/'current.json');s=data['config']['m']
        for at,digest in data['checkpoints'].items():
            if a.at and int(at)not in a.at:continue
            if name in ('jetty','harborlight') and at not in ('0','1750','2450','2800','3150','3500','3850','4200'):continue
            path=BUILD/'nets'/name/('net'+at+'.npz')
            assert sha(path)==digest
            vec=tr.joined(get_net(path))
            for time in a.times:
                out=root/f'{name}_{at}_{time}.npz'
                if out.exists():continue
                budget(2440)
                info[:,2]=np.where(s==side,np.maximum(op,time),400)
                ret=dll.replay29(n,info.ctypes.data,u.ctypes.data,hz.ctypes.data,vec.ctypes.data,end.ctypes.data,None,0)
                assert 0<=ret<40
                change=end[:,0]-base
                assert not np.any(change[s!=side])
                np.savez_compressed(out,res=end,delta=change,sha=digest)
                print(st,name,at,time,'gain',int(change.sum()),*(str(k)+'%+d'%change[g==k].sum()for k in np.unique(g)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('nets',nargs='+')
    p.add_argument('--times',type=int,nargs='+',default=[14])
    p.add_argument('--at',type=int,nargs='+')
    p.add_argument('--studies',nargs='+',default=['stove','chalk'])
    a=p.parse_args()
    for st in a.studies:work(a,st)

