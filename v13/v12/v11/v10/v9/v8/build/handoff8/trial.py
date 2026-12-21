"""Compact evaluation using fixed teammate models, common starts, and role swap."""
from pathlib import Path
import sys,time,json,os,itertools,statistics
from multiprocessing import get_context
D=Path(__file__).resolve().parent
V=D.parents[1]
B=V/'base'
W=V/'v7'/'v6'
if not (W/'src/neural_partner.py').is_file():W=V.parent/'lab4-v7'/'v6'
if not (B/'submission.py').is_file() or not (W/'build/zoo6/partner6.py').is_file():
    raise FileNotFoundError('Expected base/ for V7-S plus v7/v6/ or ../lab4-v7/v6/ for the local teammate models.')
sys.path[:0]=[str(B),str(W/'src'),str(W/'build/zoo6')]
from submission import Agent,Episode
from dynamics import initial,decode,encode,step
from core import kitchen
from neural_partner import Neural
from partner6 import Partner
from arena.maps import generate
from functools import lru_cache
@lru_cache(1)
def agent():return Agent(B)
def maps(ids):
    pub=json.loads((V/'public-maps.json').read_bytes())
    return [pub[i] if i<10 else generate('handoff',i) for i in ids]
def run(job):
    m,role,name,mode,n,seed,trace=job
    start=time.perf_counter()
    seeds=[seed+j for j in range(n)]
    obs=[initial(m,q) for q in seeds]
    for x in obs[1::2]:x['players'].reverse()
    k=kitchen(obs[0])
    act=agent()
    act.reset([s+101 for s in seeds],role)
    partner=Neural() if name=='neural' else Partner(name)
    partner.reset([s+501+role*11001 for s in seeds],1-role)
    states=[encode(k,x) for x in obs]
    feed=[z[role] in k.feed for z in states]
    events=[[] for _ in seeds]
    delays=[[] for _ in seeds]
    prev=[0]*n
    stats=[dict(pots=[0,0],onions=0,plates=0,supply=0,unhandled=0,unserved=0,wait=0,turn=0,special=0,noi=0) for _ in seeds]
    capture=[[] for _ in seeds]
    if mode!='base':
        import pass8
        old=Episode.act
        Episode.act=pass8.wrap(old,mode)
    for t in range(400):
        a,b=act.act_batch(obs),partner.act_batch(obs)
        for j,(x,y) in enumerate(zip(a,b)):
            oldstate=states[j]
            c=0 if oldstate[1] in k.feed else 1
            f=1-c
            ca,fa=(x,y) if c==role else (y,x)
            if trace:capture[j].append((t,oldstate[f]//4,oldstate[c]//4,oldstate[2+f],oldstate[2+c],oldstate[4],oldstate[5],fa,ca))
            st=stats[j]
            if act.sessions[j].response.special:st['special']+=1
            if fa==4:st['wait']+=1
            if oldstate[2+c]==1:
                if max(oldstate[4])>20 and all(h!=3 for p,h in oldstate[5]):st['unhandled']+=1
                if min(oldstate[4])==0 and all(h!=5 for p,h in oldstate[5]):st['unserved']+=1
            if min(oldstate[4])==0:st['turn']+=1
            new,r=step(k,oldstate,*((y,x) if role else (x,y)))
            if oldstate[2+c] in (3,5) and new[2+c]!=oldstate[2+c]:
                if new[2+c]==9:
                    for l,timer in enumerate(oldstate[4]):
                        if timer==0 and new[4][l]==23:st['pots'][l]+=1
                elif oldstate[2+c]==3:
                    if new[4]==oldstate[4]:st['noi']+=1
                    st['onions']+=1
                else:st['plates']+=1
            if oldstate[2+f] in (3,5) and new[2+f]==1:st['supply']+=1
            if new[2+c]!=oldstate[2+c]:
                delays[j].append(t-prev[j]);prev[j]=t
            states[j]=new
            if r:events[j].append(t+1)
            obs[j]=decode(k,new,t+1)
    if mode!='base':Episode.act=old
    if trace:(D/f"trace_{mode}_{m['id']}_{role}_{name}.json").write_text(json.dumps(capture))
    return dict(map=m['id'],role=role,partner=name,mode=mode,n=n,seed=seed,feed=feed,orders=list(map(len,events)),events=events,stats=stats,delay=[max(d+[399-u]) for u,d in zip(prev,delays)],sec=round(time.perf_counter()-start,2))
def group(rows):
    d={}
    for r in rows:
        for j,f in enumerate(r['feed']):
            key=(r['mode'],r['map'] if not r['map'].startswith('handoff-') else 'generated',r['partner'],'feed' if f else 'cook')
            z=d.setdefault(key,dict())
            st=r['stats'][j]
            for k,v in dict(mean=r['orders'][j],delay=r['delay'][j],a=st['pots'][0],b=st['pots'][1],**{a:b for a,b in st.items() if a!='pots'}).items():z.setdefault(k,[]).append(v)
    for i,(k,z) in enumerate(sorted(d.items())):
        if not i:print('\t'.join(['    mode/map/tm/role','n']+list(z)))
        print(' '.join(k),len(z['mean']),*(round(statistics.mean(v),2) for v in z.values()),sep='\t')
def trial(file,ids,n=8,seed=872101,partners=('rush','team','neural'),modes=('base',),trace=False,workers=3,roles=(0,1)):
    t=time.perf_counter()
    jobs=[(m,role,name,mode,n,seed+idx*1000,trace) for idx,m in enumerate(maps(ids)) for name in partners for role in roles for mode in modes]
    rows=[]
    with get_context('spawn').Pool(workers) as pool:
        for row in pool.imap_unordered(run,jobs):
            rows.append(row)
            if len(rows)%10==0:print(len(rows),'/',len(jobs),round(time.perf_counter()-t,2),flush=True)
    (D/file).write_text(json.dumps(dict(jobs=len(jobs),time=time.perf_counter()-t,rows=rows),separators=(',',':')))
    group(rows)
if __name__=='__main__':
    if sys.argv[1]=='baseline':trial('base.json',[2,8,87100,87101,87102,87103],8,trace=True)
    elif sys.argv[1]=='group':
        group([row for v in sys.argv[2:] for row in json.loads((D/v).read_bytes())['rows']])
    else:
        import runs
        runs.launch(sys.argv[1])

