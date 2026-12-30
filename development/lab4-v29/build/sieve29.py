"""Compare recovery policies from full Python traces. Only skip episodes where the
minimum run of stationary observations never occurred, so no intervention was possible.
"""
from spot29 import *
from dynamics import initial,step,encode,decode
from core import kitchen
import duel27,peers28,spot29
def run(a):
    budget(a.guard)
    base=a.tag
    import standin29
    settings=a.modes
    modes=[int(x)for x in settings]
    spot29.fallback=peers28.file
    bench25.file=locator
    agent,ref,src=init(a.tag)
    import submission
    routine=submission.Episode.act
    code=sha(BUILD/'standin29.py')
    for r in a.maps[a.offset::a.mod]:
        if a.study=='dev' and r%5==4:continue
        if a.study=='dev' and a.family and [4,2,1,0,3][r%5]not in a.family:continue
        if a.study=='dev':
            m,roster=getroster('dev',r);games=roster['ppo']
        else:
            m=r
            games=[f.name[len(str(r))+1:-5]for f in sorted((WORK/'studies'/a.study/a.tag).glob(f'{r}-*.json')) if read(f)['group']not in ('rule','bc')]
        root=WORK/'studies'/a.study/a.tag
        spec=terrain(m)
        k=kitchen(initial(spec,183))
        state=m if m<10 else 10+standin29.family(k)
        begin=time.perf_counter()
        sums=np.zeros((len(modes),5),'i')
        for name in games:
            f=root/f'{r}-{name}.json'
            if not f.exists():
                if a.skip:continue
                while not f.exists():time.sleep(8.)
            meta=read(f)
            assert sha(locator(m,name))==meta['cfg']['peer']and ref==meta['cfg']['agent']
            tr=np.load(f.with_suffix('.npz'))['tr'].astype(int)
            counts=np.asarray(meta['orders'])
            starts=meta['seeds']
            for u,mode in enumerate(modes):
                output=WORK/'studies'/'sieve'/a.study/base/f'm{mode}'/f.name
                if output.is_file():
                    saved=read(output)
                    assert saved['script']==code
                    sums[u]+=saved['summary'];continue
                budget(a.guard)
                threshold=(18,15,22,11,26,17,14,27,31,15)[mode]
                def modify(e,o):
                    old=standin29.apply(e,o,routine,{state:mode})
                    return old
                submission.Episode.act=modify
                chosen=[];changes=[];lines=[]
                for i in range(2):
                    js=[]
                    for j in range(len(starts)):
                        loc=tr[i,j,:,1]//4
                        length=np.diff(np.r_[-1,np.where(loc[1:]!=loc[:-1])[0],399])
                        if max(length)>threshold:js.append(j)
                    if not js:continue
                    side=1-i
                    obs=[initial(spec,starts[j])for j in js]
                    for j,x in zip(js,obs):
                        if j%2:x['players'].reverse()
                    agent.reset([starts[j]+1+i for j in js],i)
                    peer=bench25.Local(name,m,[starts[j]+2-i for j in js],side)
                    z=[encode(k,o)for o in obs]
                    diff=np.full(len(js),400,int)
                    orders=np.zeros(len(js),int)
                    for t in range(400):
                        aa=agent.act_batch(obs)
                        bb=peer.act_batch(obs)
                        for h,(j,x,ac,other)in enumerate(zip(js,z,aa,bb)):
                            if t<diff[h]:
                                if int(ac)!=tr[i,j,t,6]:
                                    controller=getattr(agent.sessions[h],'standin29',None)
                                    assert controller and controller.actions>0,(r,m,name,i,j,t,ac,tr[i,j,t,6])
                                    diff[h]=t
                                if int(other)!=tr[i,j,t,7]:
                                    # Recreate identical prefix when batching changes the softmax in its last digits.
                                    other=int(tr[i,j,t,7])
                            y,reward=step(k,x,*((other,ac)if i else(ac,other)))
                            z[h]=y;orders[h]+=reward;obs[h]=decode(k,y,t+1)
                    for j,when,value in zip(js,diff,orders):
                        if when==400:assert value==counts[i,j]
                        lines.append([i,j,int(when),int(counts[i,j]),int(value)])
                        if when<400:changes.append(value-counts[i,j])
                    chosen.extend(js)
                summary=[counts.size,len(chosen),len(changes),int(sum(changes)),sum(int(x[4]==0)-int(x[3]==0)for x in lines)]
                sums[u]+=summary
                output.parent.mkdir(parents=True,exist_ok=True)
                save(output,dict(script=code,reference=sha(f),family=meta['family'],rows=lines,summary=summary))
        print(a.study,r,m,[(v,l.tolist())for v,l in zip(modes,sums)],'time',round(time.perf_counter()-begin,1),flush=True)
        agent.sessions=[];retire(src)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag');ap.add_argument('study')
    ap.add_argument('modes',nargs='+')
    ap.add_argument('--mod',type=int,default=1);ap.add_argument('--offset',type=int,default=0)
    ap.add_argument('--guard',type=int,default=2980);ap.add_argument('--skip',action='store_true')
    ap.add_argument('--family',type=int,nargs='+')
    ap.add_argument('--maps',type=int,nargs='+',default=list(range(40)))
    run(ap.parse_args())
