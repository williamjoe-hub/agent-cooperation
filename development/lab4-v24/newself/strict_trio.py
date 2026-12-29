"""Paired two-role, 16-game, 400-tick regression for V22-S and the new Team.

Run from lab4-v24/newself with python -I -B strict_trio.py. The command
line selects the candidate directory. Results are written only to newself.
"""
import argparse,copy,ctypes as ct,gc,hashlib,importlib,json,os,sys,time,zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'base'/'oj.zip').is_file())
D=ROOT/'newself'
BASE=ROOT/'base'
FAMILIES=('bottleneck','multiroom','ring','open','handoff')
STRESS=[('multiroom',2514886),('multiroom',2514855),('open',3307379),('multiroom',2514731),('bottleneck',3297348),('multiroom',3277193)]
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',JAX_PLATFORMS='cpu',
                  TEMP=str(D),TMP=str(D),XDG_CACHE_HOME=str(D/'cache'),JAX_ENABLE_COMPILATION_CACHE='false')
os.environ.setdefault('XLA_FLAGS','--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')

def digest(data):
    return hashlib.sha256(data).hexdigest()

def check_base():
    f=BASE/'oj.zip'
    key=digest(f.read_bytes())
    assert key=='7f1e16c83c18fb7cf8b72f54643f553b903f90d07e4a3e605a6d497b2708f049'
    with zipfile.ZipFile(f) as z:
        for p in z.namelist():
            assert (BASE/p).read_bytes()==z.read(p),p
    return key

def memory():
    if sys.platform!='win32':return [0,0]
    a=(ct.c_ulonglong*10)()
    a[0]=ct.sizeof(a)
    ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),ct.byref(a),ct.sizeof(a))
    return [int(a[i]//1048576)for i in (2,1)]

def affinity():
    if sys.platform!='win32':return
    handle=ct.c_void_p(-1)
    a=ct.c_ulonglong();b=ct.c_ulonglong()
    if ct.windll.kernel32.GetProcessAffinityMask(handle,ct.byref(a),ct.byref(b)):
        choices=[1<<i for i in range(64) if a.value>>i&1]
        pick=choices[(len(choices)*2//3)%len(choices)]
        assert ct.windll.kernel32.SetProcessAffinityMask(handle,ct.c_ulonglong(pick))

def release():
    paths=(str(BASE),str(D))
    for name,item in list(sys.modules.items()):
        label=str(getattr(item,'__file__',''))
        if not label.startswith(paths):continue
        for fn in vars(item).values():
            if hasattr(fn,'cache_clear'):fn.cache_clear()
    gc.collect()

def setup(root):
    sys.path[0:0]=[str(root),str(D/'release'),str(BASE)]
    global submission,Team,generate,kitchen,initial,step,encode,decode,Agent
    import submission
    from pair22 import Team
    from arena.maps import generate
    from core import kitchen
    from dynamics import initial,step,encode,decode
    from submission import Agent
    assert Path(submission.__file__).resolve()==BASE/'submission.py'

def fresh(template,role,ss):
    # Each session or controller is initialized anew. Only frozen model weights are shared.
    agent=copy.copy(template)
    agent.reset([s+11+role for s in ss],role)
    return agent

def run(template,mod,f,m,j,engine=False,repeat=False,guard=25):
    n=16
    spec=generate(f,m)
    ss=[13822163+211677*j+2017*v for v in range(n)]
    if engine:
        from arena.engine import Engine
        env=Engine(spec)
        case=dict(env_seeds=ss,random_spawn=True,swap_starts=True)
        obs=env.reset(case)
    else:
        obs=[initial(spec,s)for s in ss]
        for w in obs[1::2]:w['players'].reverse()
    k=kitchen(obs[0])
    assert not template.library.get(tuple(map(tuple,obs[0]['objects'])))
    initial_z=[encode(k,o)for o in obs]
    sessions=[[fresh(template,i,ss)for i in range(2)]for _ in range(2)]
    boards=[obs,obs]
    zs=[initial_z[:],initial_z[:]]
    totals=[[0]*n for _ in range(2)]
    rewards=[[],[]]
    history=[]
    acts=[[],[]]
    wall=[[[]for _ in range(2)]for _ in range(2)]
    cpu=[[[]for _ in range(2)]for _ in range(2)]
    joint=[hashlib.sha256(),hashlib.sha256()]
    first=[400]*n
    path=[bytearray() for _ in range(2)]
    for t in range(400):
        if repeat:history.append(boards[1])
        for v,Policy in enumerate((Team,mod.Team)):
            # The source constructs its Team once in Episode.__init__.
            submission.Team=Policy
            pairs=[]
            for i,agent in enumerate(sessions[v]):
                w=time.perf_counter();c=time.process_time()
                a=agent.act_batch(boards[v])
                cpu[v][i].append(time.process_time()-c);wall[v][i].append(time.perf_counter()-w)
                assert type(a) is list and len(a)==n and all(type(q)is int and 0<=q<6 for q in a)
                assert all(q.active for q in agent.sessions),(f,m,v,i,t)
                pairs.append(a)
            left,right=pairs
            joint[v].update(bytes(left+right))
            acts[v].append((left,right))
            changes=[]
            for i,(a,b) in enumerate(zip(left,right)):
                if v:
                    ref=acts[0][-1]
                    if (a,b)!=(ref[0][i],ref[1][i]) and first[i]==400:
                        first[i]=t
                z,r=step(k,zs[v][i],a,b)
                assert z==sessions[v][0].sessions[i].expected==sessions[v][1].sessions[i].expected
                zs[v][i]=z
                changes.append(r)
                totals[v][i]+=r
                path[v].append(6*a+b)
            rewards[v].append(changes)
            boards[v]=[decode(k,z,t+1)for z in zs[v]]
    assert min(first)>=guard,(f,m,first)
    if engine:
        for v in range(2):
            env.reset(case)
            expected=initial_z[:]
            for t,(a,b)in enumerate(acts[v]):
                board,r,_=env.step(a,b)
                assert r.tolist()==rewards[v][t],(m,v,t,r.tolist(),rewards[v][t])
                expected=[step(k,z,x,y)[0] for z,x,y in zip(expected,a,b)]
                assert [encode(k,o)for o in board]==expected,(m,v,t)
    if repeat:
        submission.Team=mod.Team
        for role in range(2):
            active=sessions[1][role]
            active.reset([s+11+role for s in ss],role)
            singles=[fresh(template,role,[ss[i]]) for i in range(2)]
            for t,batch in enumerate(history):
                expected=acts[1][t][role]
                assert active.act_batch(batch)==expected,(m,t,role,'reset')
                for i,single in enumerate(singles):
                    assert single.act_batch([batch[i]])==[expected[i]],(m,t,role,i,'single')
    diffs=[b-a for a,b in zip(*totals)]
    assert min(diffs)>=0,(m,diffs)
    result=dict(f=f,m=m,episode_seeds=ss,orders=totals,gain=diffs,first_change=first,
        digest=[x.hexdigest()for x in joint],digest_pair=[digest(row)for row in path],
        initial=initial_z,mem=memory(),engine=engine,reset_single=repeat,
        cpu=[[dict(total=sum(row),peak=max(row),tick=row.index(max(row)),opening=row[:28])
            for row in roles]for roles in cpu],
        wall=[[dict(total=sum(row),peak=max(row),tick=row.index(max(row)),opening=row[:28])
            for row in roles]for roles in wall])
    return result

def capacity():
    if sys.platform!='win32':return 5000
    a=(ct.c_ulonglong*16)()
    a[0]=ct.sizeof(a)
    assert ct.windll.psapi.GetPerformanceInfo(ct.byref(a),a[0])
    return (a[2]-a[1])*a[10]//1048576

def main():
    global Team
    parser=argparse.ArgumentParser()
    parser.add_argument('--candidate',default='vault24')
    parser.add_argument('--source',default=str(D/'release'))
    parser.add_argument('--count',type=int,default=60)
    parser.add_argument('--offset',type=int,default=800)
    parser.add_argument('--guard',type=int,default=12)
    parser.add_argument('--name',default='strict_trio.json')
    parser.add_argument('--engine',action='store_true')
    parser.add_argument('--stress',action='store_true')
    parser.add_argument('--repeat',action='store_true')
    parser.add_argument('--pin',action='store_true')
    args=parser.parse_args()
    if args.engine or args.pin:affinity()
    if capacity()<2048:raise RuntimeError('insufficient available commit before workload')
    base=check_base()
    root=Path(args.source).resolve()
    setup(root)
    mod=importlib.import_module(args.candidate)
    assert Path(mod.__file__).resolve()==root/(args.candidate+'.py')
    import early24,cadence24
    hashes={name:digest(Path(module.__file__).read_bytes()) for name,module in ((args.candidate,mod),('early24',early24),('cadence24',cadence24))}
    keys=dict(base=base,modules=hashes,python=sys.version.split()[0],source=str(root),cases=[])
    print('inputs',keys,flush=True)
    template=Agent(BASE)
    output=D/Path(args.name).name
    total=0
    combined=0
    first=Team
    for j in range(args.offset,args.offset+args.count):
        if args.stress:
            if j>=len(STRESS):break
            f,m=STRESS[j]
        else:
            f,m=FAMILIES[j%len(FAMILIES)],86702801+32771*j
        release()
        warned=False
        while capacity()<2048:
            if not warned:print('waiting for free commit',capacity(),flush=True)
            warned=True
            time.sleep(8)
        start=time.perf_counter()
        Team=first
        r=run(template,mod,f,m,j,args.engine,args.repeat,args.guard)
        Team=cadence24.Team
        second=run(template,mod,f,m,j,args.engine,False,27)
        for key in ('orders','digest','digest_pair'):
            assert r[key][1]==second[key][1],(m,key)
        assert r['initial']==second['initial']
        r['other']=second
        r['mem']=memory()
        r['elapsed']=time.perf_counter()-start
        combined+=sum(second['gain'])
        keys['cases'].append(r)
        output.write_text(json.dumps(keys,ensure_ascii=False,indent=1),encoding='utf-8')
        total+=sum(r['gain'])
        c=r['cpu'][1][0]
        print(j,f,m,'scores',*[sum(v)/16 for v in r['orders']],'delta',sum(r['gain']),
              'total',total,'extra',sum(second['gain']),combined,'first',min(r['first_change']),min(second['first_change']),'candidate',round(c['total'],3),
              round(c['peak'],3),c['tick'],'elapsed',round(r['elapsed'],3),
              'mem',r['mem'],flush=True)
        if r['mem'][0]>1400:raise RuntimeError('review memory before continuing')

if __name__=='__main__':main()
