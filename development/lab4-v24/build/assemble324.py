"""Validate a real-start asynchronous schedule for the public split double stove."""
from lab24 import *
sys.path.insert(0,str(R/'shortcuts/release'))
sys.path.insert(0,str(R/'shortcuts/release/extended'))
from train24 import makeplan,env,extract,entry_key,coord,export
from extend24 import initial_rows
from dynamics import step,encode,initial
from routes10 import improve
from itertools import product
import argparse
def solution(path,m=3):
    d=extract(path.read_text().splitlines()[-1])
    n,end,flip,t=d
    if n<27:return
    src=(116,128)
    for ss in (src,src[::-1]):
        r=makeplan(m,d,starts=[ss])
        if r:
            return r
    raise ValueError(path)
def build(folder):
    sols={}
    for path in sorted((D/'squad'/'sides').glob('*.txt')):
        if not path.with_suffix('.json').exists():continue
        row=solution(path)
        if row is None:continue
        key=entry_key(row)
        if key not in sols or len(row[2])<len(sols[key][0][2]):sols[key]=row,path
    folder=folder.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    data=initial_rows(R/'shortcuts/release/extended/shortcuts24.npz')
    data[3]=[v[0] for v in sols.values()]
    artifact=folder/'shortcuts24.npz'
    for key,(sol,p)in sols.items():
        print('pair',key,p.stem,len(sol[1]),len(sol[2]))
        (folder/(p.stem+'.txt')).write_bytes(p.read_bytes())
    export(artifact,data)
    k=env(3)
    entries=coord.load_library(artifact)[tuple(map(tuple,initial(public()[3],0)['objects']))]
    cases=[]
    from submission import Agent
    agent=Agent(R/'base')
    from submission import Episode
    for side,face1,face2 in product((0,1),range(4),range(4)):
        o=initial(public()[3],71);o['players'][0]['direction']=face1;o['players'][1]['direction']=face2
        if side:o['players'].reverse()
        z=encode(k,o)
        agent.reset([9131],0)
        base=Episode(agent,o).plan
        cand=improve(k,z,base,entries)
        def check(plan):
            u=z;n=0;at=[]
            for t,(a,b) in enumerate(plan[:400]):
                u,d=step(k,u,a,b);n+=d
                if d:at.extend([t+1]*d)
            return n,at[-1]
        x,y=check(base),check(cand)
        assert (x==y and base==cand) or y[0]>x[0]
        cases.append((side,face1,face2,x,y))
    for side in range(2):
        rows=[r for r in cases if r[0]==side]
        print(side,sum(x[3][0]for x in rows),sum(x[4][0]for x in rows))
    save(folder/'schedule.json',dict(source=sha(__file__),model=sha(artifact),picked=[p.stem for r,p in sols.values()],cases=cases))
if __name__=='__main__':
    build(D/'double'/sys.argv[1])
