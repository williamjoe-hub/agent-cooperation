"""Frozen local frontier across different geometry and newly trained teammates."""
from lab24 import *
from dynamics import encode, decode, initial, step
from core import kitchen
from scratchbench24 import Actor, target
import argparse,gc,ctypes
sys.path.insert(0,str(D/'active'))
from rangetrain24 import board,replicate
import fixed,adjust
W=D/'frontier'
def free():
    if os.name!='nt':return 8192
    class Info(ctypes.Structure):
        _fields_=[('size',ctypes.c_uint),('load',ctypes.c_uint)]+[(n,ctypes.c_ulonglong)for n in ('physical','availphys','total','available','virt','avvirt','ex')]
    p=Info();p.size=ctypes.sizeof(p)
    return int(p.available/1048576) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(p)) else 8192
def guard(limit=1000):
    while free()<limit:
        gc.collect();time.sleep(6)
def warm(j):
    s=board(j)
    folder=R/'unseen'/'actors' if j<8 else W/'warm'
    folder.mkdir(exist_ok=True,parents=True)
    fixed.D=adjust.D=folder
    fixed.W=(72,88,64,96)[j%4]
    fixed.N=17+(j*5)%10
    fixed.EPOCHS=18+(j*3)%7
    adjust.N=12+(j*3)%5
    adjust.UPDATES=8+(j*2)%5
    if not (folder/f'map{j}.json').exists():fixed.train(j,104683,s)
    if not (folder/f'rl{j}.json').exists():adjust.fit(j,130127,s)
    return folder/f'rl{j}.npz'
def ml(names,j):
    if names=='warm':return 'adjusted'
    if names=='ppo':return f'range-{replicate(j)}-128'
    if names=='short':return f'range-{replicate(j)}-64'
    if names=='rules':return ('delivery','balanced','patient')[(j+j//4)%3]
    if names=='bc':return ('olive','clerk','slate','jade','lake','moss','amber','ocean')[(j*3+j//8)%8]
    return names
def rival(j,tag,seeds,i):
    if tag.startswith('range'):return Actor(j,tag,seeds,i)
    if tag=='adjusted':
        fixed.D=warm(j).parent
        return fixed.Fixed(tag,j,seeds,i)
    return opponent(tag,j,seeds,i)
def boardset(lo,hi):
    s=set()
    for j in range(lo,hi):
        k=board(j)
        key=tuple(k['grid'])
        if key in s:raise ValueError(j)
        s.add(key)
    return range(lo,hi)
def sources(c):
    root=R/'base' if c.archive=='base' else R/'candidates'/c.archive/'src'
    archive=freeze(root)
    sys.path[:0]=[str(root),str(R/'team'/'release')]
    if c.archive=='base':
        import service22
        service22.load=lambda p:{}
    import submission,lastcall24
    assert Path(submission.__file__).resolve().parent==root
    a=submission.Agent(root);ep=submission.Episode
    return a,ep,ep.act,lastcall24,archive
def fitchoice(ep,fn,lastcall,name):
    if name.startswith('release-') or name=='native':ep.act=fn;return {}
    if name=='team':
        def control(e,o):
            if e.active or not e.response.unseen or e.k.bridge:return fn(e,o)
            return lastcall.choose(e,o,fn)
        ep.act=control
        return dict(lastcall=sha(lastcall.__file__))
    mod,_,num=name.partition('-');m=__import__(mod)
    def control(e,o):
        if e.active or not e.response.unseen or e.k.bridge:return fn(e,o)
        return m.take(e,o,fn,lastcall,int(num or 0))
    ep.act=control
    return dict(module=sha(m.__file__),lastcall=sha(lastcall.__file__))
def resultkey(c,j,fam,key):
    return W/'runs'/key/f'{j}_{fam}_{c.count}_{c.start}.json'
def run(c):
    agent,ep,fn,last,stamp=sources(c)
    for j in c.ids:
        spec=board(j)
        k=kitchen(initial(spec,777))
        n=c.count
        seeds=[c.start+j*1733+x*7919 for x in range(n)]
        for fam in c.families:
            tag=ml(fam,j)
            if tag.startswith('range') and not target(tag,j).is_file():
                print('not ready',j,tag,flush=True);continue
            if tag=='adjusted'and j>=8 and not (W/'warm'/f'rl{j}.json').exists():continue
            for key in c.keys:
                dest=resultkey(c,j,fam,key)
                if dest.exists()and not c.replace:continue
                guard()
                sx=time.perf_counter()
                version=fitchoice(ep,fn,last,key)
                record=[];peak=elapsed=0.;counts=[];events=[];log=[]
                for i in range(2):
                    obs=[initial(spec,v)for v in seeds]
                    for o in obs[1::2]:o['players'].reverse()
                    agent.reset([x+i+1 for x in seeds],i)
                    b=rival(j,tag,[x+2-i for x in seeds],i^1)
                    state=[encode(k,o)for o in obs]
                    bsum=np.zeros(n,int);stats=np.zeros((n,11),int)
                    acts=[]
                    for t in range(400):
                        s=time.perf_counter()
                        aa=agent.act_batch(obs)
                        cost=time.perf_counter()-s;peak=max(peak,cost);elapsed+=cost
                        bd=b.act_batch(obs)
                        acts.append(''.join(chr(65+int(u)*6+int(v))for u,v in zip(aa,bd)))
                        for l,(u,v)in enumerate(zip(aa,bd)):
                            z=state[l]
                            a0,a1=(v,u)if i else (u,v)
                            new,r=step(k,z,a0,a1)
                            bsum[l]+=r
                            st=stats[l]
                            if new[3-i]!=z[3-i]:
                                h=z[3-i];x=new[3-i]
                                if h==3 and z[5]==new[5]:st[0]+=1
                                if x==9:st[1]+=1
                                if h==9 and z[5]==new[5]:st[2]+=1
                                st[3]+=1
                            if new[i]//4!=k.moves[z[i]][u]//4:st[4]+=1
                            if new[i^1]//4==z[i^1]//4:st[5]+=1
                            if 0 in z[4]:st[6]+=1
                            if new[i]//4==z[i]//4:st[7]+=1
                            if z[2+i]==3 and new[2+i]==1 and new[5]==z[5]:st[8]+=1
                            if new[2+i]==9 and z[2+i]!=9:st[9]+=1
                            if any(x==9 for c,x in z[5]):st[10]+=1
                            state[l]=new;obs[l]=decode(k,new,t+1)
                    log.append(acts)
                    record.append(bsum.tolist());events.append(stats.tolist())
                    counts.append([getattr(h,'uses24',0)for h in agent.sessions])
                m=read(resultkey(c,j,fam,'team'))['orders'] if resultkey(c,j,fam,'team').exists() else record
                a=np.array(record);b=np.array(m)
                data=dict(stamp=stamp,tag=tag,board=spec,j=j,family=fam,seeds=seeds,orders=record,events=events,script=sha(__file__),components=version,acts=log,act=elapsed,maxbatch=peak,hits=counts,wall=time.perf_counter()-sx)
                save(dest,data)
                print(j,fam,key,a.sum(),a.sum()-b.sum(),int((a==0).sum()),'hits',int(np.sum(counts)),'act',round(elapsed,3),'batch',round(peak,3),'sec',round(data['wall'],2),flush=True)
        # Discard geometry-dependent pure-state caches to limit dev memory.
        for mod in list(sys.modules.values()):
            if not getattr(mod,'__file__',None)or not str(mod.__file__).startswith(str(R)):continue
            for v in list(vars(mod).values()):
                if type(v).__name__=='_lru_cache_wrapper':v.cache_clear()
        gc.collect()
def parse_ids(s):
    if ':'in s:return list(range(*map(int,s.split(':'))))
    return [int(x)for x in s.split(',')]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ids',type=parse_ids)
    p.add_argument('keys',nargs='+');p.add_argument('--families',nargs='+',default=['warm'])
    p.add_argument('--count',type=int,default=4);p.add_argument('--start',type=int,default=1724003)
    p.add_argument('--replace',action='store_true');p.add_argument('--archive',default='base')
    c=p.parse_args()
    if any(x.startswith('release-') for x in c.keys):assert c.keys==['release-'+c.archive]
    if c.keys==['train']:
        for j in c.ids:
            guard(1210)
            path=warm(j);print('warm',j,sha(path),flush=True)
    else:run(c)

