from record26 import *
import submission, copy
import hashlib
artifact=WORK/os.environ['SELFPATH26']if 'SELFPATH26' in os.environ else BASE
assert Path(submission.__file__).resolve().parent==artifact,submission.__file__
old_scene=scene
def scene(j):
    if j<600:return old_scene(j)
    n=j-600
    assert 0<=n<20
    return 'multiroom',29801777+2893*n,[29901111+1931*n+29*i for i in range(16)]
def paired(j,template,ref):
    f,m,seeds=scene(j)
    spec=generate(f,m)
    obs=[initial(spec,seed) for seed in seeds]
    for o in obs[1::2]:o['players'].reverse()
    k=kitchen(obs[0]);z=[encode(k,o) for o in obs]
    agents=[copy.copy(template),copy.copy(template)]
    for i,agent in enumerate(agents):agent.reset([s+i+1 for s in seeds],i)
    if ref:
        summary=json.loads((ref/f'{j}.json').read_text())
        assert (summary['f'],summary['m'],summary['seeds'])==(f,m,seeds)
        assert json.loads(json.dumps(z))==summary['initial']
        old=summary['base']['score']
        with np.load(ref/f'{j}.npz')as data:A0=data['a']
        assert hashlib.sha256(A0.tobytes()).hexdigest()==summary['base']['digest']
    initial_z=z[:]
    A=np.empty((400,16),np.uint8);scores=[0]*16;ts=[];elapsed=[];rss=[];splits=[]
    for t in range(400):
        if t:obs=[decode(k,u,t)for u in z]
        p=time.perf_counter()
        c=time.process_time()
        x=agents[0].act_batch(obs)
        d=time.process_time()
        y=agents[1].act_batch(obs)
        e=time.process_time()
        ts.append(e-c);elapsed.append(time.perf_counter()-p)
        splits.append((d-c,e-d))
        if t<100:rss.append(mem()[2])
        if t<70 and mem()[2]>1050:raise RuntimeError(('memory',j,t,mem()))
        for i,(a,b)in enumerate(zip(x,y)):
            assert 0<=a<6 and 0<=b<6
            A[t,i]=6*a+b
            z[i],r=step(k,z[i],a,b);scores[i]+=r
    digest=hashlib.sha256(A.tobytes()).hexdigest()
    out=dict(score=scores,peak=max(ts),total=sum(ts),cpu=ts[:110],digest=digest,
             worst=ts.index(max(ts)),split=np.sum(splits,axis=0).tolist(),split_peak=np.max(splits,axis=0).tolist(),
             wall=max(elapsed),t_wall=sum(elapsed),resident=max(rss),mem=mem())
    rec=dict(f=f,m=m,seeds=seeds,j=j,initial=initial_z,base=out)
    if ref:
        delta=[a-b for a,b in zip(scores,old)]
        changed=[int(np.flatnonzero(ai!=bi)[0]) if not np.array_equal(ai,bi) else 400 for ai,bi in zip(A.T,A0.T)]
        rec.update(old=old,delta=delta,change=changed,old_peak=summary['base']['peak'],old_total=summary['base']['total'])
        assert min(changed)>=12,(j,changed)
        if min(delta)<0:print('REGRESSION',j,delta,changed,flush=True)
    print(j,f,round(sum(scores)/16,4),'gain',sum(rec.get('delta',[])),'first',min(rec.get('change',[400])),
          'peak',round(out['peak'],3),'t',out['worst'],'total',round(out['total'],3),'wall',round(out['wall'],3),
          'mem',out['resident'],out['mem'][3], 'free', free_commit(),flush=True)
    return rec,A
if __name__=='__main__':
    lo,hi,dst,*other=sys.argv[1:]
    ref=WORK/other[0] if other and other[0]!='-' else None
    dst=WORK/dst;dst.mkdir(exist_ok=True)
    template=submission.Agent(artifact)
    print(artifact,submission.Team,mem(),flush=True)
    for j in list(map(int,other[1:])) or range(int(lo),int(hi)):
        if (dst/f'{j}.json').is_file():continue
        clear();power(3800)
        rec,A=paired(j,template,ref)
        np.savez_compressed(dst/f'{j}.npz',a=A)
        (dst/f'{j}.json').write_text(json.dumps(rec,indent=1))



