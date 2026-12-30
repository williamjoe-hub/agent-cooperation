"""Verify exported m7 feedback on actual Islet and equal random streams, role by role."""
import os,sys,time,json,argparse,hashlib
from pathlib import Path
HOME=Path(__file__).resolve().parent
V29=HOME.parents[2]/'lab4-v29'
W30=HOME.parents[1]
sys.path.insert(0,str(V29/'build'))
from common29 import *
import spot29,duel27,peers28,bench25
os.environ['TMP']=os.environ['TEMP']=str(W30/'temp')
spot29.WORK=HOME
source=V29/'variants'/'islet'/'src'
sys.path[:0]=[str(source),str(HOME)]
import submission,narrow30
assert Path(submission.__file__).parent==source
bench25.file=peers28.file
def run(a):
    budget(3220)
    meta=read(source.parent/'package.json')
    assert meta['files']=={p.name:sha(p)for p in source.iterdir()if p.is_file()}
    original=submission.Episode.act
    agent=submission.Agent(source)
    library=HOME/(a.candidate+'.npz')
    spec=read(library.with_suffix('.json'))
    assert sha(library)==spec['sha']
    narrow30.TABLE=library.name
    calls=[0,0,0]
    def hook(e,o):
        x=narrow30.act(e,o,original)
        if getattr(e,'changed30',-1)==o['step']:
            calls[0]+=1
            if not hasattr(e,'counted30'):e.counted30=True;calls[1]+=1
        calls[2]+=1
        return x
    tag=HOME/'proof';tag.mkdir(exist_ok=True)
    entries=[]
    for st in a.splits:
        folder=V29/'studies'/st/'gale' if st!='stove'else R27/'studies/stove/gale'
        for f in sorted(folder.glob('7-*.json')):
            rec=read(f)
            if a.groups and rec['group']not in a.groups:continue
            entries.append((st,rec))
    pairs=[]
    start=time.perf_counter()
    for st,rec in entries[a.skip::a.stride]:
        n=rec['n']if not a.n else a.n
        seed=rec['cfg']['seed']if not a.seed else a.seed
        name=rec['name']
        fn=spot29.bob if name in spot29.BC else bench25.Local
        src=peers28.file(7,name)if name not in spot29.BC else D26/'exotic25.py'
        assert sha(src)==rec['cfg']['peer']
        scores=[]
        for label,act,sig in [('islet',original,meta['archive']),(a.candidate,hook,sha(library))]:
            path=tag/f'{label}-{st}-{name}-{n}-{seed}.json'
            cfg=dict(base=meta['archive'],tag=label,net=sig,version=sha(HOME/'narrow30.py')if label!='islet'else None,actor=sha(src),engine=sha(D26/'bench25.py'),st=st,n=n,name=name,seed=seed)
            if path.is_file():
                obj=read(path);assert obj['config']==cfg
            else:
                if time.perf_counter()-start>103:
                    print('budget','stopped after',len(pairs),'pairs',flush=True);return
                submission.Episode.act=act
                calls[:]=[0,0,0]
                raw,_=bench25.run_one(agent,fn,7,name,n,seed,False)
                obj=dict(config=cfg,orders=raw['orders'],group=rec['group'],calls=list(calls),times=raw['times'])
                save(path,obj)
            scores.append(np.array(obj['orders']))
        base,new=scores;delta=new-base
        pairs.append(delta)
        print(st,name,'n',delta.size,'net',delta.sum(),'base',round(base.mean(),3),'new',round(new.mean(),3),'changed',*obj['calls'][:2],'sec',round(time.perf_counter()-start,2),flush=True)
    count=sum(x.size for x in pairs)
    print('games',count,'net',sum(x.sum()for x in pairs),'roles',*[sum(x[i].sum()for x in pairs)for i in (0,1)],flush=True)
    submission.Episode.act=original
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('candidate');p.add_argument('splits',nargs='+')
    p.add_argument('--groups',nargs='+');p.add_argument('--n',type=int);p.add_argument('--seed',type=int)
    p.add_argument('--stride',type=int,default=1);p.add_argument('--skip',type=int,default=0)
    run(p.parse_args())
