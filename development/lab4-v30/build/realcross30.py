"""Run the complete incumbent against training-only policies, retaining exact prefixes and raw orders.
Never substitute an approximate actor for the original episode on the control side.
"""
from bench30 import *
from oartrain30 import pool,allowed,locate
from wharffit30 import roster as training_roster

def partners(m):
    skip=('live64','live65','live66','live67','live70','spar','mix15','survey')
    groups=[training_roster(m,'pure'),training_roster(m,'mid')]+[pool(m,config) for config in ('even','weak','strong','slow')]
    names=list(dict.fromkeys(t for row in groups for t in row))
    seen=set()
    for key in ('chalk','burn','stove','rust','held'):
        for root in (R27/'studies'/key/'base',V/'studies'/key/'islet',HOME/'studies'/key/'dory'):
            for f in root.glob(f'{m}-*.json'):
                a=read(f)
                if 'cfg' in a:seen.add(a['cfg']['peer'])
    keep=[];used=set(seen)
    for key in names:
        if not allowed(m,key)or key.startswith(skip):continue
        path=locate(m,key)
        if not path.is_file():continue
        h=sha(path)
        if h in used:continue
        used.add(h)
        keep.append((key,h))
    np.random.default_rng(681853).shuffle(keep)
    return keep
def run(cfg):
    budget(cfg.guard)
    m=cfg.m
    root=HOME/'supply'/cfg.base/f'room{m}'
    root.mkdir(parents=True,exist_ok=True)
    table=partners(m);print('count',len(table),'shard',cfg.part,cfg.split,flush=True)
    agent,ref,src=load_model(cfg.base)
    run_one=s.bench25.run_one
    s.bench25.public=lambda:{m:public()[m]}
    s.bench25.file=locate
    assert 0<=cfg.part<cfg.split and cfg.n<=16
    code=memo([P/'realcross30.py',P/'bench30.py',D26/'bench25.py',P/'oartrain30.py'])
    for wave in range(cfg.rounds):
        for j in range(cfg.part,len(table),cfg.split):
            budget(cfg.reserve)
            key,h=table[j]
            seed=cfg.seed+294579*wave+1240809*j+2601*m
            assert sha(locate(m,key))==h
            dest=root/f'{key}_r{wave}.npz'
            manifest=dest.with_suffix('.json')
            basis=dict(m=m,base=ref,agent=cfg.base,name=key,peer=h,seed=seed,n=cfg.n,group=j,round=wave,code=code)
            if manifest.exists():
                record=read(manifest);assert basis==record['basis'] and sha(dest)==record['hash']
                continue
            time0=time.perf_counter()
            output,hz=run_one(agent,s.bench25.Local,m,key,cfg.n,seed,True)
            assert hz.shape==(2,cfg.n,400,24)and np.array_equal(hz[:,:,:,10].sum(2),output['orders'])
            np.savez_compressed(dest,tr=hz)
            elapsed=round(time.perf_counter()-time0,3)
            save(manifest,dict(basis=basis,steps=cfg.n*800,summary=output,hash=sha(dest),elapsed=elapsed))
            print(j,wave,key,round(float(np.mean(output['orders'])),3),elapsed,flush=True)
            agent.sessions=[]
            if (j//cfg.split)%7==6:gc.collect()
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('m',type=int);arg.add_argument('part',type=int);arg.add_argument('split',type=int)
    for k,v in dict(seed=98751361,n=16,rounds=2,base='dory',guard=3480,reserve=2120).items():
        arg.add_argument('--'+k,type=type(v),default=v)
    run(arg.parse_args())
