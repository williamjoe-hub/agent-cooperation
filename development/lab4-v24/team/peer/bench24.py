"""Paired per-map comparisons. Tests reuse the exact same role and teammate RNG."""
from scenes24 import *
import ctypes,importlib
def memory():
    class pmc(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('pg',ctypes.c_ulong)]+[(key,ctypes.c_size_t) for key in ['wp','w','pp','p','np','n','ps','psp','b']]
    a=pmc()
    a.cb=ctypes.sizeof(a)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(a),a.cb)
    return [round(getattr(a,key)/1048576,1) for key in('wp','w','psp','b')]
ORIG=Episode.act
def install(variant):
    if variant=='v22':
        Episode.act=ORIG
        return
    name,_,mode=variant.partition('_')
    mod=importlib.import_module(name)
    mod.MODE=int(mode or 0)
    def do(e,obs):
        if not e.active and e.response.unseen and not e.k.bridge:
            return mod.choose(e,obs,ORIG)
        return ORIG(e,obs)
    Episode.act=do
def save(path,data):path.write_bytes(zlib.compress(pickle.dumps(data,protocol=5),1))
def load(path):return pickle.loads(zlib.decompress(path.read_bytes()))
def file(j,who,n,variant,run):return CSV / f'{j}-{who}-{n}-{variant}-{run}.dat'
def purge(full=False):
    for m in list(sys.modules.values()):
        if m is None or not getattr(m,'__file__',None) or Path(m.__file__).parent!=S: continue
        if not full and m.__name__ not in ('robust','cross','reconnect','corridor','work13','open9','serve9','cache9'):continue
        for f in list(vars(m).values()):
            if isinstance(f,type) and getattr(f,'__module__',None)==m.__name__:
                for v in vars(f).values():
                    if isinstance(v,staticmethod):v=v.__func__
                    if hasattr(v,'cache_clear'):v.cache_clear()
            elif hasattr(f,'cache_clear'):f.cache_clear()
    gc.collect()
def run_map(agent,j,who,n,variant,run=0):
    path=file(j,who,n,variant,run)
    if path.exists():return load(path)
    m=make(j)
    k=kitchen(initial(m,0))
    out={'map':m,'zone':area(k),'j':j,'who':who,'n':n,'variant':variant,'traces':[],'scores':[]}
    if variant=='check':install('v22')
    else:install(variant)
    base=file(j,who,n,'v22',run)
    replay=load(base) if variant!='v22' and not os.getenv('FULL') and base.exists() else None
    t0=time.perf_counter()
    dt=bt=tmax=0.
    for i in range(2):
        ss=[15859630+100001*j+397*ix+run*9867 for ix in range(n)]
        obs=[initial(m,q)for q in ss]
        for o in obs[1::2]:o['players'].reverse()
        ally=peer(j,who,[s+2-i for s in ss],1-i)
        agent.reset([s+1+i for s in ss],i)
        w=[encode(k,o)for o in obs]
        if replay:
            agent.sessions=[Episode(agent,o)for o in obs]
            traces=replay['traces'][n*i:n*i+n]
        tr=[[]for _ in obs]
        cnt=[0]*n
        for t in range(400):
            tt=time.perf_counter()
            if replay:
                acts=[]
                for jx,e in enumerate(agent.sessions):
                    if e.active:
                        rec=traces[jx][t]
                        assert w[jx]==rec[:6]
                        if rec[9]:
                            act=rec[6]
                        else:
                            e.active=False
                            act=e.original_act(obs[jx])
                            assert act==rec[6]
                    else:act=e.act(obs[jx])
                    acts.append(act)
            else:acts=agent.act_batch(obs)
            d=time.perf_counter()-tt
            dt+=d
            tmax=max(tmax,d)
            if t and not any(e.active for e in agent.sessions):bt+=d
            bcts=ally(obs)
            for v,z in enumerate(w):
                a,b=int(acts[v]),int(bcts[v])
                w[v],r=step(k,z,*((b,a) if i else (a,b)))
                e=agent.sessions[v]
                tr[v].append(z+(a,b,r,int(e.active),getattr(e,'touched',0)))
                cnt[v]+=r
                obs[v]=decode(k,w[v],t+1)
        out['scores']+=cnt
        out['traces']+=tr
    out.update(ours=dt,after=bt,peak=tmax,seconds=time.perf_counter()-t0)
    if variant=='check':assert out['traces']==replay['traces']
    save(path,out)
    return out
def group(k):
    if k in ('balanced','delivery','patient'):return 'Rule'
    if k=='adjusted':return 'PG'
    if k in ('fixed','decisive','broad'):return 'BC'
    return 'BCgen'
RULE=('balanced','delivery','patient')
GEN1=('mint','glow','peach','quartz','tide','jasper','luna','clay')
GEN2=('delta','kiwi','bronze','lagoon','sky','scout','lilac','pilot','porter','olive','drift','sienna')
def jobs(split):
    # Offset style and seed across repeats of a family.
    idx={'fit':(0,12),'test':(12,24),'train':(24,54),'blind':(54,90),'extra':(24,36),'transfer':(36,54),'practice':(54,66),'final':(66,90),'alley':(90,102),'alley-dev':(90,96),'alley-test':(96,102)}
    a,b=idx[split]
    z=GEN1 if split in ('fit','train') else GEN2
    for j in range(a,b):
        yield j,(RULE[(j%4+j//6)%3],'fixed','adjusted',z[(j+j//6)%len(z)])
def main():
    split=sys.argv[1]
    variants=sys.argv[2].split(',')
    n=int(sys.argv[3])
    groups=sys.argv[4].split(',')if len(sys.argv)>4 else []
    run=int(sys.argv[5])if len(sys.argv)>5 else 0
    if not os.getenv('FULL'):
        # The board-specific public lookup table has no entry on generated layouts.
        import service22
        service22.load=lambda p:{}
    agent=Agent(S)
    print('start',memory(),flush=True)
    t=time.perf_counter()
    for j,who in jobs(split):
        for name in who:
            if groups and group(name) not in groups:continue
            for var in variants:
                out=run_map(agent,j,name,n,var,run)
                print(j,out['map']['family'],name,var,out['scores'],round(out['ours'],2),round(out['after'],2),round(out['seconds'],2),memory()[-1],round(time.perf_counter()-t),flush=True)
                if memory()[-1]>480:purge()
        purge(True)
if __name__=='__main__':main()

