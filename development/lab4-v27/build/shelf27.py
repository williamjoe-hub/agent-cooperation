"""Opening reachability with known geometry. Simulate all accepted movements before staging a plan."""
from lab27 import *
import argparse,subprocess
OUT=D27/'self';OUT.mkdir(exist_ok=True)
os.environ['TEMP']=os.environ['TMP']=str(ROOT/'temp')
sys.path.insert(0,str(R/'self'))
from geometry25 import move_book,base_positions,shelves,write_problem,public as board
from target26 import aimed
from verify25 import step
os.environ['TEMP']=os.environ['TMP']=str(ROOT/'temp')
def compute(a):
    if (OUT/a.out/'result.json').exists():return
    guard(a.guard)
    m=a.m;goal={7:15,9:14,6:17,4:17,5:13}[m]
    k,_=board(m)
    layout=shelves(a.shelf)
    info=move_book(k,layout)
    entries,refs,real=base_positions(m,'known',goal,(0,),info,k)
    dest=OUT/a.out
    dest.mkdir(exist_ok=True)
    restrict=None if a.filter<0 else aimed(m,a.filter)
    write_problem(dest/'plan.in',k,layout,entries,food=a.food,dishes=a.plates,early=23,lag=a.lag,limit=a.counters,orientation=restrict)
    cmd=[str(OUT/'repeat27.exe'),str(dest/'plan.in'),str(dest/'plan.out'),str(a.cap),str(goal),'0',str(a.gap)]
    if available()<a.guard-500:guard(a.guard)
    tic=time.perf_counter()
    with (dest/'plan.log').open('w')as f:
        done=subprocess.run(cmd,stderr=f,check=False)
    if done.returncode:
        print((dest/'plan.log').read_text().splitlines()[-4:],flush=True)
        return
    rows=[]
    for l in (dest/'plan.out').read_text(encoding='ascii').splitlines():
        idx,n,target,d,flip,*seq=l.split()
        assert int(idx)==len(rows)
        rows.append((int(d),int(flip),seq[0]if seq else ''))
    hist=Counter()
    seq={}
    for sid,indices in refs:
        t,j=indices[0]
        d,flip,path=rows[j]
        hist[d]+=1
        if d<=400:
            z=real[j];total=0
            for u in path:
                z,y=step(k,z,*divmod(ord(u)-48,6));total+=y
            assert total>=goal
            seq[str(sid)]=path
    data=dict(config=vars(a),covered=len(refs),wins=len(seq),goal=goal,initial=len(rows),hist=sorted(hist.items()),seconds=time.perf_counter()-tic,
              plans=seq,stage=sha(__file__))
    save(dest/'result.json',data)
    print(m,a.shelf,len(entries),len(refs),'matched',len(seq),'best',data['hist'][:5],float(data['seconds']),flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('out');q.add_argument('m',type=int);q.add_argument('shelf')
    for k,v in dict(lag=20,gap=15,cap=4500000,plates=2,food=3,counters=3,filter=-1,guard=5400).items():q.add_argument('--'+k,type=int,default=v)
    compute(q.parse_args())

