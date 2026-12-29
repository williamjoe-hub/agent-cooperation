"""Paired comparisons on independent map seeds. The inference code never receives these IDs."""
import guard
guard.pause()
import gc,time,hashlib,importlib,sys,json,zlib,pickle,os,zipfile
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parents[1]
BASE=D.parent/'base'
OFFICIAL=R/'tmp'/'lab4'/'src'
TESTERS=R/'lab4-v24'/'team'/'release'
sys.path[:0]=[str(D),str(BASE),str(OFFICIAL),str(TESTERS)]
import numpy as np
import submission,core,dynamics,router24
from dynamics import encode,decode,initial,step
from arena.maps import generate,FAMILIES
from pool24 import peer
assert Path(submission.__file__).parent==BASE
STYLES=('balanced','delivery','patient')
DEV=('glow','mint','jasper','clay','quartz','tide','peach','luna')
VAL=('delta','kiwi','bronze','lagoon','sky','scout','lilac','pilot','porter','olive','drift','sienna')
RAW=D/'samples'
RAW.mkdir(exist_ok=True)
CONTROL='v25'
ORIG=submission.Episode.act
DEFAULT='e20294d6e19d9175e2ceec650500f927a34ec2b63bc70afa964aca16a614080e'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def audit_zip():
    f=BASE/'oj.zip'
    with f.open('rb')as src:assert hashlib.file_digest(src,'sha256').hexdigest()==DEFAULT
    with zipfile.ZipFile(f)as z:
        files=[n for n in z.namelist()if not n.endswith('/')]
        for n in files:
            assert n==Path(n).name and z.read(n)==(BASE/n).read_bytes(),n
    return dict(sha256=DEFAULT,files=len(files))
def seed(j):
    assert 0<=j<999
    return 28015559+977*j
def family(j):return ('multiroom','bottleneck','open','ring')[j%4]
def map_for(j):return generate(family(j),seed(j))
def episode_seed(j,v):return 28000000+((113019+1291*j+65537*v)%999990)
TUNE=('delta','kiwi','bronze','scout')
FINAL=('lagoon','sky','lilac','pilot','porter','olive','drift','sienna')
def partner(j,p):
    row,kind=divmod(j,4)
    if p.startswith('screen'):return TUNE[(kind+row+int(p[6:]or 0))%len(TUNE)]
    if p.startswith('blind'):return FINAL[(kind*3+row+int(p[5:]or 0))%len(FINAL)]
    if p.startswith('coach'):return STYLES[(kind+row+int(p[5:]or 0))%3]
    if p.startswith('learn'):return DEV[(3*kind+row+int(p[5:]or 0))%8]
    if p.startswith('hold'):return VAL[(5*kind+row+int(p[4:]or 0))%12]
    if p.startswith('rule'):return STYLES[(j+j//5+int(p[4:]or 0))%3]
    if p.startswith('bc'):return DEV[(j+3*(j//8)+int(p[2:]or 0))%len(DEV)]
    if p.startswith('new'):return VAL[(j+5*(j//12)+int(p[3:]or 0))%len(VAL)]
    return p
def ranges(field):
    out=[]
    for v in field.split(','):
        if ':' in v:out.extend(range(*map(int,v.split(':'))))
        else:out.append(int(v))
    return out
def make(j,n):
    spec=map_for(j)
    seeds=[episode_seed(j,v)for v in range(n)]
    obs=[initial(spec,a)for a in seeds]
    for o in obs[1::2]:o['players'].reverse()
    return obs,seeds
def samplefile(j,who,n,tag):
    folder=RAW/tag
    folder.mkdir(exist_ok=True)
    return folder/f'{j:03d}-{who}-{n}.dat'
def read(path):return pickle.loads(zlib.decompress(path.read_bytes()))
def write(path,d):
    f=path.with_name(path.name+'.partial')
    f.write_bytes(zlib.compress(pickle.dumps(d,protocol=5),1))
    f.replace(path)
def purge():
    for mod in list(sys.modules.values()):
        path=getattr(mod,'__file__',None)
        if not path or Path(path).parent not in (D,BASE,TESTERS,D/'release',D/'round1',D/'release2',D/'release3'):continue
        for fn in vars(mod).values():
            if isinstance(fn,type)and getattr(fn,'__module__',None)==mod.__name__:
                for g in vars(fn).values():
                    if isinstance(g,staticmethod):g=g.__func__
                    if hasattr(g,'cache_clear'):g.cache_clear()
            elif hasattr(fn,'cache_clear'):fn.cache_clear()
    gc.collect()
def safe():
    if guard.mem()[0]>375 or guard.free()<3200:purge()
    guard.pause()
    guard.check()
def install(tag):
    if tag==CONTROL:
        submission.Episode.act=ORIG
        return
    name,_,mode=tag.partition('-')
    mod=importlib.import_module(name)
    mod.MODE=int(mode or 0)
    def dispatch(e,o):
        if e.surface24 is None and e.response.unseen and not e.active:
            return mod.choose(e,o,ORIG)
        return ORIG(e,o)
    submission.Episode.act=dispatch
def run(agent,j,who,n,tag,force=False,fresh=False,extra=''):
    out=samplefile(j,who,n,tag+extra)
    if out.exists()and not force:return read(out)
    safe()
    install(tag)
    spec=map_for(j)
    old=samplefile(j,who,n,CONTROL)
    previous=None if fresh or tag==CONTROL or not old.exists()else read(old)
    traces=[]
    scores=[]
    timings=[];cpu=[];memory=[]
    started=time.perf_counter()
    for i in (0,1):
        obs,seeds=make(j,n)
        if who in ('pro','im'):
            from pros import Pro
            ally=Pro(who,j,[x+2-i for x in seeds],1-i)
        elif who in ('fixed','decisive','broad','adjusted'):
            import fixed
            fixed.D=D/'actors'
            ally=fixed.Fixed(who,j,[x+2-i for x in seeds],1-i)
        else:
            ally=peer(who)
            ally.reset([x+2-i for x in seeds],1-i)
        agent.reset([x+1+i for x in seeds],i)
        k=core.kitchen(obs[0])
        zs=[encode(k,o)for o in obs]
        tr=[[]for _ in obs];cnt=[0]*n
        if previous:agent.sessions=[submission.Episode(agent,o)for o in obs]
        for t in range(400):
            stamp=time.process_time()
            begin=time.perf_counter()
            if previous:
                acts=[]
                for v,(e,o)in enumerate(zip(agent.sessions,obs)):
                    if e.active:
                        row=previous['traces'][i*n+v][t]
                        assert row[:6]==zs[v]
                        if row[9]:a=row[6]
                        else:
                            e.active=False
                            a=e.original_act(o)
                            assert a==row[6],(j,who,i,v,t,a,row)
                    else:a=e.act(o)
                    acts.append(a)
            else:acts=agent.act_batch(obs)
            timings.append(time.perf_counter()-begin)
            cpu.append(time.process_time()-stamp)
            if t%5==0 or t<10:memory.append((i,t,*guard.mem()))
            if not t:
                assert all(e.surface24 is None and e.response.unseen for e in agent.sessions),(j,who,agent.sessions[0].surface24)
            if t%40==0:guard.check()
            others=ally.act_batch(obs)
            for v,(a,b)in enumerate(zip(acts,others)):
                assert 0<=a<=5 and int(a)==a
                a,b=int(a),int(b)
                e=agent.sessions[v]
                next_z,r=step(k,zs[v],*((b,a)if i else(a,b)))
                tr[v].append(zs[v]+(a,b,r,e.active,getattr(e,'new25',0)))
                cnt[v]+=r
                obs[v]=decode(k,next_z,t+1)
                zs[v]=next_z
        traces.extend(tr)
        scores.extend(cnt)
        if guard.mem()[0]>420:purge()
    d=dict(j=j,seed=seed(j),layout=spec,who=who,n=n,tag=tag,scores=scores,traces=traces,
           decision=sum(timings),peak=max(timings),elapsed=time.perf_counter()-started,replay=bool(previous),
           timings=timings,cpu=cpu,memory=memory)
    write(out,d)
    return d
def main():
    where,groups,n,models=sys.argv[1:5]
    n=int(n)
    print(audit_zip(),guard.mem(),flush=True)
    agent=submission.Agent(BASE)
    print('init',guard.mem(),flush=True)
    started=time.perf_counter()
    for j in ranges(where):
        for group in groups.split(','):
            who=partner(j,group)
            for v in models.split(','):
                d=run(agent,j,who,n,v)
                print(j,d['layout']['family'],who,v,d['scores'],[tr[-1][-1]for tr in d['traces']],round(d['decision'],3),round(d['peak'],3),guard.mem(),round(time.perf_counter()-started,1),flush=True)
        purge()
if __name__=='__main__':main()








