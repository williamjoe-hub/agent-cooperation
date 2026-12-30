"""Evaluate true paired changes after the first changed action, preserving the peer random stream."""
from headroom29 import *
from dynamics import decode
import duel27,peers28,spot29,copy,random
from lastmeal29 import Window
spot29.fallback=peers28.file
bench25.file=locator
def check(k,row,i,t,z):
    y=row[t]
    assert tuple(y[:6])==tuple([z[i],z[1-i],z[2+i],z[3-i],*z[4],*([23]if len(k.pots)==1 else[])]),t
def simulate(peer,k,z,t,i,j,seed,ww,a,row):
    g=peer.rng[0]=np.random.default_rng(seed+2-i)
    g.random(t)
    value=0
    for h in range(t,400):
        if h>t:
            ww.observe(z,i,h)
            a=ww.finish(k,z,i,h)
        b=peer.act_batch([decode(k,z,h)])[0]
        if h==t:b=row[h,7]
        z,gain=step(k,z,*((b,a)if i else(a,b)))
        value+=gain
    return value
def one(f,m,k,modes):
    msg=read(f.with_suffix('.json'))
    group=msg['group'];name=msg['name']
    if group in ('rule','rules','bc'):return
    path=locator(m,name)
    if 'peer' in msg['cfg']:assert sha(path)==msg['cfg']['peer']
    tr=np.load(f)['tr'].astype(int)
    starts=msg['seeds']
    sims=[]
    for i in (0,1):
        peer=bench25.Local(name,m,[133],1-i)
        for j,row in enumerate(tr[i]):
            result=np.zeros((len(modes),4),'i')
            result[:,0]=400
            trigger=Window()
            pending=set(range(len(modes)))
            begin=315
            z=unpack(row[begin],i,len(k.pots))
            if row[begin,11]>4:
                z=unpack(row[0],i,len(k.pots))
                for h in range(begin):
                    a,b=row[h,6:8]
                    z,_=step(k,z,*((b,a)if i else(a,b)))
            for t in range(begin,400):
                if not pending:break
                a,b=row[t,6:8]
                trigger.observe(z,i,t)
                if t>=328:
                    check(k,row,i,t,z)
                    branches={}
                    for d in tuple(pending):
                        u=trigger.engage(k,z,i,t,a,modes[d])
                        if u is None:continue
                        if u not in branches:
                            branches[u]=simulate(peer,k,z,t,i,j,starts[j],copy.copy(trigger),u,row)
                        result[d]=[t,int(row[t:,10].sum()),branches[u],u]
                        pending.remove(d)
                z,_=step(k,z,*((b,a)if i else (a,b)))
            sims.append(result)
    return np.stack(sims)
def run(pool,modes,maps,stem):
    root=WORK/'studies'/'endrun'/stem/pool
    root.mkdir(parents=True,exist_ok=True)
    sig=sha(BUILD/'lastmeal29.py')
    for r in maps:
        m,files=getrows(pool,r);spec=terrain(m);k=kitchen(initial(spec,0))
        if k.bridge or not files:continue
        now=time.perf_counter();out=[];names=[];groups=[];refs=[]
        for f in files:
            budget(3020)
            target=root/(f.stem+'.npz')
            if target.is_file():
                f0=np.load(target)
                assert tuple(f0['modes'])==tuple(modes) and str(f0['code'])==sig
                sims=f0['sims']
            else:
                sims=one(f,m,k,modes)
                if sims is None:continue
                msg=read(f.with_suffix('.json'))
                np.savez_compressed(target,code=sig,ref=sha(f),sims=sims,modes=modes,group=msg['group'],m=m,family=spec['family'])
            out.extend(sims)
        if out:
            arr=np.array(out)
            delta=arr[:,:,2]-arr[:,:,1]
            print(pool,r,spec['family'],len(out),delta.sum(0).tolist(),round(time.perf_counter()-now,2),flush=True)
        retire(BASE/'src')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stem');p.add_argument('pool',nargs='+')
    p.add_argument('--modes',type=int,nargs='+',default=[1,2,3,4,5,9,13,22,24,33,42,44,53])
    p.add_argument('--maps',type=int,nargs='+')
    p.add_argument('--mod',type=int,default=1);p.add_argument('--offset',type=int,default=0)
    a=p.parse_args()
    for st in a.pool:run(st,a.modes,(a.maps or list(range(40 if st=='dev'else 10)))[a.offset::a.mod],a.stem)

