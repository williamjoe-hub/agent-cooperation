"""Find useful buffer choices by exact joint event search on independent training kitchens."""
from setup30 import *
import spot29 as spot
from exhaust29 import move_book,write_problem,EXE
from core import kitchen
from dynamics import initial,step,encode
import stock25,pick2
import argparse,collections,re,subprocess
BOX=HOME/'lattice'
def choices(k):
    ans={}
    def add(name,sites,cap=3):
        if sites in [v[0]for v in ans.values()] or not sites:return
        m=sum(1 for c in tuple(j for j,h in sites)+k.onions+k.plates+k.goals+k.pots for p,d in k.dist[c].items() if d==1)+len(k.floor)
        if m>64:return
        ans[name]=(sites,min(len(sites),cap))
    ans['bare']=((),0)
    for n,(spec,cap)in enumerate(pick2.propose(k)):add('default'+str(n),spec,cap)
    for name,spec in stock25.selections(k).items():add(name,spec)
    top=stock25.choices(k)
    for h in (1,2,3):
        good=[(c,1<<h)for x,c,t,*_ in top if t==h and sum(d==1 for d in k.dist[c].values())>=2]
        if len(good)>=2:add('cross'+str(h),tuple(sorted(good[:2])))
        for j,c in enumerate(good[:2]):add('single'+str(h)+'_'+str(j),(c,))
    return ans
def serialize(k,sites):
    return [((c%k.w,c//k.w),''.join(a for j,a in enumerate('ops',1)if mask&(1<<j)))for c,mask in sites]
def value(k,zs,sites,cap,tmp,params):
    layout=serialize(k,sites)
    info=move_book(k,layout)
    if len(info[0])>64 or len(info[1])>38:return {'fail':'wide'}
    inp=tmp.with_suffix('.in');out=tmp.with_suffix('.out')
    qs=[(info[3][u],info[3][v],0,0,23,23,0,400,1)for u,v in zs]
    write_problem(inp,k,layout,qs,food=3,dishes=2,early=23,lag=params.lag,limit=max(1,cap))
    proc=subprocess.run([str(EXE),str(inp),str(out),str(params.cap),'28','0',str(params.gap)],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    logs=proc.stdout.decode('ascii',errors='replace').splitlines()
    if proc.returncode:return dict(fail=logs[-1] if logs else str(proc.returncode))
    row=next(a for a in logs if a.startswith('done')).split()
    size=int(row[1]);edges=int(row[3])
    scores=[];cost=[];use=collections.Counter()
    for j,line in enumerate(out.read_text('ascii').splitlines()):
        ix,n,target,t,ft,path=line.split()
        n=int(n);t=int(t);assert int(ix)==j and n==int(target)
        assert t==len(path)
        z=(*zs[j],1,1,(23,23),());r=0
        if j<params.replay:
            for char in path:
                old=z
                z,bill=step(k,z,*divmod(ord(char)-48,6))
                r+=bill
                if len(z[-1])>len(old[-1]):use.update(set(z[-1])-set(old[-1]))
            assert r==n
        scores.append(n);cost.append(t)
    assert len(scores)==len(qs)
    return dict(size=size,edges=edges,scores=scores,cost=cost,usage=[[a,b,n]for (a,b),n in use.most_common()])
def search(a):
    root=BOX/a.name;root.mkdir(parents=True,exist_ok=True)
    tmp=root/('scratch'+str(os.getpid()))
    for idx in a.maps:
        budget(a.guard)
        assert idx%5 in (0,1,2,3)
        m,roster=spot.getroster('train',idx)
        board=spot.terrain(m)
        assert board['family']in ('multiroom','bottleneck','open','ring')
        obs=[initial(board,78113401+j*12131+m*413)for j in range(a.n)]
        k=kitchen(obs[0])
        pairs=[encode(k,o)[:2]for o in obs]
        path=root/(str(idx)+'.json')
        data=dict(map=board['map_hash'],i=idx,family=board['family'],m=m,starts=[list(p)for p in pairs],cap=a.cap,gap=a.gap,lag=a.lag,
            code=memo([P/'lattice30.py',EXE,Path(stock25.__file__),Path(pick2.__file__)]))
        old={}
        if path.exists():
            old=read(path);d=old.pop('outcomes')
            assert old==data
            old=d
        start=time.perf_counter()
        for label,(sites,cap)in choices(k).items():
            if label in old:continue
            if a.guard>0 and len(old)%5==0:budget(a.guard)
            out=value(k,pairs,sites,cap,tmp,a)
            old[label]=dict(**out,sites=sites,owned=cap)
            if a.verbose:print(idx,label,out.get('fail')or(f"{out['size']} {np.mean(out['scores']):.3f}"),flush=True)
        save(path,dict(data,outcomes=old))
        base=[v['scores']for l,v in old.items()if 'fail' not in v and (l.startswith('default')or l=='bare')]
        allv=[v['scores']for v in old.values()if 'fail' not in v]
        if not base:print('skipped',idx,len(old),flush=True);continue
        u=np.max(base,0);w=np.max(allv,0)
        print(idx,m,board['family'],len(old),len(allv),round(np.mean(u),3),round(np.mean(w),3),int((w-u).sum()),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name')
    p.add_argument('--maps',nargs='+',type=int,default=[i for i in range(160)if i%5!=4])
    p.add_argument('--verbose',action='store_true')
    for arg,val in dict(guard=2440,cap=520000,lag=0,gap=64,n=16,replay=1).items():p.add_argument('--'+arg,default=val,type=int)
    search(p.parse_args())
