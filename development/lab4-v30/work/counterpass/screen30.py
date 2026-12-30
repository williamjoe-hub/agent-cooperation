"""Paired current-episode overlays over Islet. Development split only."""
from pathlib import Path
import os,sys,time
HERE=Path(__file__).resolve().parent
V30=HERE.parents[1]
V29=V30.parent/'lab4-v29'
sys.path.insert(0,str(V29/'build'))
import common29
os.environ['TEMP']=os.environ['TMP']=str(V30/'temp')
from shelfscore29 import *
from pathlib import Path
import collections
def loadlib():
    dll=c.CDLL(str(HERE/'cove30.dll'))
    I=c.c_int;U=c.c_void_p
    for key,args,r in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),('alter29',[I,c.c_float,I,I],None),('coveReplay',[I]+[U]*6+[I],I)]:
        f=getattr(dll,key);f.argtypes=args;f.restype=r
    return dll
def histories(m,s):
    if s!='seaside':
        return actors(m,s)
    files=sorted((WORK/'studies/seaside/gale').glob(f'{m}-live*.json'))
    disks=[];ids=[];hist=[];uniforms=[];sides=[];ticks=[];expected=[]
    spec=terrain(m);width=len(spec['grid'][0])
    for r,f in enumerate(files):
        d=read(f);v,t=d['name'][4:].split('-')
        model=D26/'partners'/f'peer_{m}_{v}'/f'net{t}.npz'
        assert d['cfg']['peer']==sha(model)and d['cfg']['map']==spec['map_hash']
        disks.append(model)
        x=np.load(f.with_suffix('.npz'))['tr']
        for i in (0,1):
            for j,seed in enumerate(d['seeds']):
                ids.append((i,r,400));hist.append(x[i,j])
                uniforms.append(np.random.default_rng(seed+2-i).random(400))
                sides.append(x[i,j,0,0]//4%width<width//2);ticks.append(int(t))
    return config(spec,disks),np.array(ids,'i2'),np.array(hist,'i2'),np.array(uniforms,'f'),np.array(sides,'i'),np.array(ticks,'i')
def compare_seaside(m,hit):
    files=sorted((WORK/'studies/seaside/gale+berthtest29+3850+1750+same').glob(f'{m}-live*.json'))
    return np.array([read(p)['orders']for p in files]).ravel()[hit]
def layouts(s):
    if s=='seaside':return range(163,253,5)
    return range(4,40,5)if s=='dev'else range(53,133,5)
def parse(s):
    code,scale,delay,until=(s+(':1:0:400',':0:400',':400','')[s.count(':')]).split(':')
    return sum(int(x,0)for x in code.split('+')),float(scale),int(delay),int(until)
def run(a):
    start=time.perf_counter()
    budget(3220)
    dll=loadlib()
    out=HERE/a.folder
    out.mkdir(exist_ok=True,parents=True)
    weights=[tr.joined(get_net(BUILD/'nets'/name)) for name in ('harborlight/net1750.npz','jetty/net3850.npz')]
    variants=list(dict.fromkeys(([(0,1.,0,400)]+[parse(z)for z in a.mode]+[(1<<h,1.,0,400)for h in a.bits])))
    digest=sha(HERE/'cove30.dll')
    for study in a.study:
        agg=collections.defaultdict(list); names={}
        for m in layouts(study):
            if a.maps and m not in a.maps:continue
            if (V30/'temp/PAUSE').exists():return
            budget(3220)
            if (V30/'temp/PAUSE').exists() or time.perf_counter()-start>540:return
            kit,ids,hist,u,side,tick=histories(m,study)
            activate(dll,kit)
            detect=hist[:,:,19]==7
            first=np.where(detect.any(1),detect.argmax(1),400)
            ids[:,2]=first
            for role in a.side:
                variants=[(0,1.,0,400)]+[parse(x)for x in (a.give if role else a.take)] if a.give and a.take else variants
                names[role]=variants
                hit=(side==role)
                meta,roll,z=ids[hit],u[hit],hist[hit]
                count=len(meta)
                slate=[];labels=[]
                dest=out/f'{study}_{m}_{role}.npz'
                if dest.exists():
                    old=np.load(dest)
                    if str(old['code'])==digest:
                        slate=list(old['results']);labels=[tuple(q)for q in old['variants']]
                    else:raise ValueError('Different build: '+str(dest))
                before=len(labels)
                actor=weights[role]
                n=[]
                for var in variants:
                    if var not in labels:
                        if len(labels)%16==0:budget(3180)
                        res=np.empty((count,6),'i2')
                        dll.alter29(*var)
                        ret=dll.coveReplay(count,meta.ctypes.data,roll.ctypes.data,z.ctypes.data,actor.ctypes.data,res.ctypes.data,None,0)
                        if not 0<=ret<15:raise RuntimeError((m,ret))
                        labels.append(var);slate.append(res)
                    n.append(slate[labels.index(var)][:,0])
                if before!=len(labels):
                    np.savez_compressed(dest,code=digest,results=np.array(slate),variants=np.array(labels),tick=tick[hit],side=side[hit],ids=meta)
                base=np.array(n[0]);idx=np.array(n,dtype=int)
                prior=WORK/'studies/quay'/study
                nm=('harborlight_1750','jetty_3850')[role]
                if study=='seaside':
                    expected=compare_seaside(m,hit)
                    if not np.array_equal(expected,base):print('python difference',m,role,(base-expected).sum(),(base!=expected).sum())
                else:
                    prev=np.load(prior/f'{m}_{nm}_0.npz')
                    expected=(hist[:,:,10].sum(1)+prev['delta'])[hit]
                    assert np.array_equal(expected,base),(m,base,expected)
                gain=(idx-base).sum(axis=1)
                agg[role].append((idx-base))
                best=int(gain.argmax())
                print(study,m,role,len(base),len(np.unique(idx,axis=0)),'gain',gain[best],variants[best],'elapsed',round(time.perf_counter()-start,1),flush=True)
        for role,runs in agg.items():
            variants=names[role]
            use=np.concatenate(runs,axis=1)
            wins=np.stack([row.sum(1)for row in runs]).T
            print('role',role,'n',use.shape[1])
            for i in np.argsort(-use.sum(1))[:12]:
                print(variants[i],int(use[i].sum()),int((use[i]>0).sum()),int((use[i]<0).sum()),wins[i].tolist())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder')
    p.add_argument('--study',nargs='+',choices=('dev','isledev','seaside'),default=['dev'])
    p.add_argument('--side',nargs='+',type=int,default=[1,0])
    p.add_argument('--maps',nargs='+',type=int)
    p.add_argument('--mode',nargs='*',default=[])
    p.add_argument('--take',nargs='*',default=[])
    p.add_argument('--give',nargs='*',default=[])
    p.add_argument('--bits',nargs='*',default=[],type=int)
    run(p.parse_args())
