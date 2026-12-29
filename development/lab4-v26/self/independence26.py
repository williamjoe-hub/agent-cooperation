"""Verify that the aggregate action sequence is independent of adjacent episodes."""
from setup26 import *
from old_public import read
from record26 import scene,generate
import copy,hashlib
import submission
def replay(model,k,states,expected=None,scores=None):
    n=len(states)
    players=[copy.copy(model),copy.copy(model)]
    for i,p in enumerate(players):p.reset([29000012+i+3*u for u in range(n)],i)
    count=[0]*n;actions=np.empty((400,n),np.uint8)
    peak=total=0
    for t in range(400):
        view=[decode(k,z,t)for z in states]
        c=time.process_time()
        x,y=[p.act_batch(view)for p in players]
        q=time.process_time()-c;peak=max(peak,q);total+=q
        for v,ab in enumerate(zip(x,y)):
            actions[t,v]=6*ab[0]+ab[1]
            states[v],r=step(k,states[v],*ab)
            count[v]+=r
    if expected is not None:
        bad=np.nonzero(actions!=expected)
        assert not len(bad[0]),(bad[0][:6],bad[1][:6])
    if scores is not None:assert count==scores,(count,scores)
    return dict(size=n,score=count,peak=peak,total=total,mem=mem()[3],digest=hashlib.sha256(actions.tobytes()).hexdigest())
def candidates5():
    from packfive26 import five
    plans=five('m5a')
    ids=[]
    for pos,moves,rows in plans.values():
        ids.append(rows[0])
    return ids[:14]+[0,1]
def cases(model,j,indices):
    if j<=9:
        k,_=public(j)
        Q,A,R=read(j)
        states=[(int(Q[v,0]),int(Q[v,1]),1,1,(23,)*len(k.pots),())for v in indices]
        target=[27]*len(indices)if j==3 else [13]*14+[12,12]
        return replay(model,k,states,scores=target)
    row=json.loads((WORK/'fresh26'/f'{j}.json').read_text())
    f,m,seeds=scene(j)
    assert (f,m,seeds)==(row['f'],row['m'],row['seeds'])
    k=kitchen(initial(generate(f,m),seeds[0]))
    def unpack(z):
        return tuple(z[:4])+(tuple(z[4]),tuple(map(tuple,z[5])))
    states=[unpack(row['initial'][v])for v in indices]
    with np.load(WORK/'fresh26'/f'{j}.npz')as z:expect=z['a'][:,indices]
    target=[row['base']['score'][v]for v in indices]
    return replay(model,k,states,expect,target)
if __name__=='__main__':
    artifact=WORK/os.environ['SELFPATH26']
    assert Path(submission.__file__).resolve().parent==artifact
    model=submission.Agent(artifact)
    out={}
    for j,indices in ((3,list(range(16))),(3,list(range(16,32))),(5,candidates5()), (422,list(reversed(range(16)))),(447,[1,2,1,10,15]),(434,[2,11,4,9,2,2])):
        power(4100);clear()
        z=cases(model,j,indices);z.update(j=j,indices=indices);out[len(out)]=z
        print(j,len(indices),z['score'],round(z['total'],3),round(z['peak'],3),z['mem'],flush=True)
        (WORK/'independence26.json').write_text(json.dumps(out,indent=1))

