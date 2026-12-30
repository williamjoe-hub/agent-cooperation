"""Run the frozen ZIP's two Agent objects on each legal orientation and seat."""
from setup30 import *
from bench30 import load_model
import argparse,itertools
def run(a):
    budget(a.guard)
    first,signature,path=load_model(a.tag)
    import submission,pastry30
    from dynamics import decode,step,initial
    from core import kitchen
    assert Path(pastry30.__file__).parent==path
    ref=read(HOME/'duet'/f'{a.plan}.manifest.json')
    assert sha(path/f'duet30_{a.plan}.npz')==ref['packed']
    other=submission.Agent(path)
    k=kitchen(initial(public()[3],53429));assert k.w==9
    starts=sorted((s,t)for s in k.moves for t in k.moves if (s//4%9>4)!=(t//4%9>4))
    assert len(starts)==len(ref['after'])
    rng=np.random.default_rng(438197)
    ids=rng.permutation(len(starts))
    changes=0;peak=0;wall=0
    scores=np.zeros(len(starts),'i')
    for stepno in range(0,len(ids),16):
        bunch=ids[stepno:stepno+16]
        z=[(*starts[j],1,1,(23,23),())for j in bunch]
        for role,ag in enumerate((first,other)):ag.reset((bunch+role).tolist(),role)
        for t in range(400):
            obs=[decode(k,q,t)for q in z]
            actions=[]
            for ag in (first,other):
                tick=time.perf_counter()
                m=ag.act_batch(obs)
                dt=time.perf_counter()-tick
                wall+=dt;peak=max(dt,peak)
                assert all(type(x)is int and x in range(6)for x in m)
                actions.append(m)
            for j,(u,v)in enumerate(zip(*actions)):
                z[j],r=step(k,z[j],u,v)
                assert all(ag.sessions[j].surface24==3 and ag.sessions[j].active for ag in (first,other))
                scores[bunch[j]]+=r
        assert np.array_equal(scores[bunch],np.array(ref['after'])[bunch]),(bunch,scores[bunch],np.array(ref['after'])[bunch])
        if stepno%320==0:print(stepno,peak,wall,flush=True)
    changes=int((scores>ref['before']).sum())
    print(a.tag,len(scores),changes,scores.mean(),peak,wall,flush=True)
    save(HOME/'duet'/f'{a.tag}-verified.json',dict(sha=signature,plan=ref['packed'],openings=len(starts),changed=changes,
        peak=peak,total=wall,scores=scores.tolist(),avg=scores.mean(),baseline=np.mean(ref['before'])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--plan',default='puff')
    p.add_argument('--guard',type=int,default=3020)
    run(p.parse_args())
