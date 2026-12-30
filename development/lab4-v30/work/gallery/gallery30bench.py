"""Paired isolated development checks using the frozen Islet scripts and local partners."""
from pathlib import Path
import sys,os,time,argparse,importlib
HERE=Path(__file__).resolve().parent
OLD=HERE.parents[2]/'lab4-v29'
sys.path.insert(0,str(OLD/'build'))
from common29 import *
SRC=OLD/'variants'/'islet'/'src'
sys.path[:0]=[str(SRC),str(HERE)]
os.environ['TEMP']=os.environ['TMP']=str(HERE)
import submission
import spot29,peers28
import bench25
sys.path[:0]=[str(SRC),str(HERE)]
bench25.file=spot29.locator
spot29.WORK=HERE
spot29.fallback=peers28.file
def run(a):
    assert Path(submission.__file__).parent==SRC
    stamp=read(SRC.parent/'package.json')
    assert stamp['files']=={p.name:sha(p)for p in SRC.iterdir()if p.is_file()}
    agent=submission.Agent(SRC)
    module=importlib.import_module(a.module)
    old=submission.Episode.act
    module.install(submission,a.params)
    patched=submission.Episode.act
    start=time.monotonic();base=[];trial=[]
    for pool in a.pool:
        folder=WORK/'studies'/pool/'gale'
        if not any(folder.glob('9-*.json')):folder=R27/'studies'/pool/'base'
        for f in sorted(folder.glob('9-*.json')):
            d=read(f)
            g=d['group'];name=d['name']
            if g not in a.groups or a.names and name not in a.names:continue
            if time.monotonic()-start>=a.seconds:break
            engine=spot29.bob if name in spot29.BC else bench25.Local
            selected=[]
            n=a.n or d['n']
            for model,act in [('islet',old),(a.name,patched)]:
                dst=HERE/'evidence'/pool/model/f'{name}-{n}.json'
                cfg=dict(anchor=stamp['archive'],seed=d['cfg']['seed'],peer=sha(spot29.locator(9,name)),board=d['cfg'].get('map',None),n=n,
                         patch=None if model=='islet'else sha(Path(module.__file__)),params=[]if model=='islet'else a.params)
                if dst.exists():
                    result=read(dst);assert result['cfg']==cfg
                else:
                    submission.Episode.act=act
                    out,h=bench25.run_one(agent,engine,9,name,n,d['cfg']['seed'],True)
                    result=dict(cfg=cfg,group=g,**out)
                    assert result['seeds']==d['seeds'][:n]
                    save(dst,result)
                    np.savez_compressed(dst.with_suffix('.npz'),tr=h)
                    spot29.retire(SRC)
                selected.append(result)
            ll,rr=[np.asarray(y['orders'])for y in selected]
            base.extend(ll.ravel());trial.extend(rr.ravel())
            print(pool,name,g,ll.size,int(ll.sum()),int(rr.sum()),int((rr-ll).sum()),'wall',round(time.monotonic()-start,2),flush=True)
    y=np.asarray(trial)-base
    if y.size:
        print('games',len(y),'old',round(np.mean(base),3),'new',round(np.mean(trial),3),'net',int(y.sum()),'wins',int((y>0).sum()),'loss',int((y<0).sum()),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('name');ap.add_argument('params',nargs='*')
    ap.add_argument('--module',default='gallery30trial');ap.add_argument('--n',type=int)
    ap.add_argument('--pool',nargs='+',default=['chalk','stove','rust'])
    ap.add_argument('--groups',nargs='+',default=['ppo','mid','fresh','freshmid','steadybc'])
    ap.add_argument('--names',nargs='+');ap.add_argument('--seconds',type=int,default=104)
    run(ap.parse_args())

