"""Small, matched, local benchmark. Launch only through lab4-v30/build/gate.py."""
import sys, os, argparse, json, time
from pathlib import Path
D=Path(__file__).resolve().parent
TOP=D.parents[2]
V=TOP/'lab4-v29'
TMP=D.parents[1]/'temp'
def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--n',type=int,default=2)
    ap.add_argument('--seed',type=int,default=7525821)
    ap.add_argument('--names',nargs='+',default=['live1-160','live3-96'])
    ap.add_argument('--modes',nargs='+',type=int,default=[-1,0])
    ap.add_argument('--label',default='trial')
    a=ap.parse_args()
    sys.path.insert(0,str(V/'build'))
    import spot29 as bench
    bench.WORK=D
    os.environ['TMP']=os.environ['TEMP']=str(TMP)
    src=V/'variants'/'islet'/'src'
    sys.path.insert(0,str(src))
    import submission, offload30
    assert Path(submission.__file__).parent==src
    tester=bench.bench25
    tester.file=bench.locator
    k=bench.terrain(9)
    tester.public=lambda:{9:k}
    agent=submission.Agent(src)
    prior=submission.Episode.act
    for version in a.modes:
        submission.Episode.act=prior
        if version>=0:offload30.install(submission,[version])
        for name in a.names:
            start=time.time()
            result,h=tester.run_one(agent,bench.bob if name in bench.BC else tester.Local,9,name,a.n,a.seed)
            dest=D/(a.label+'_'+str(version)+'_'+name)
            hits=[getattr(getattr(e,'offload30',None),'hits',[])for e in agent.sessions]
            print(version,name,result['orders'],'hits',hits,'wall',round(time.time()-start,2),flush=True)
            result.update(mode=version,hits_side1=hits,policy=bench.sha(D/'offload30.py'),peer=bench.sha(bench.locator(9,name)),engine=bench.sha(Path(tester.__file__)),agent=bench.sha(src.parent/'oj.zip'),seed=a.seed)
            dest.with_suffix('.json').write_text(json.dumps(result),encoding='utf8')
            bench.np.savez_compressed(dest.with_suffix('.npz'),tr=h)
        agent.sessions=[]
if __name__=='__main__':run()
