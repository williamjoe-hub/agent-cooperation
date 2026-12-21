from pathlib import Path
import sys, os, json
from concurrent.futures import ProcessPoolExecutor
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'build'))
from lab14 import R,peer,read,freeze
cases=[(1,'sky',1,11),(6,'steel',1,10),(7,'sienna',0,9),(9,'steel',1,6),(12,'sky',1,15)]
def run(job):
    ver,idx=job
    no,p,role,i=cases[idx]
    lib=R/ver
    sys.path.insert(0,str(lib))
    from submission import Agent
    from arena.engine import Engine
    from dynamics import encode
    from core import kitchen
    assert Path(sys.modules['submission'].__file__).resolve().parent==lib
    log=read(R/'logs'/(ver+'-fresh.json'))
    assert log['archive']==freeze(lib)
    m=log['maps'][no]
    row=next(r for r in log['rows']if r['map']==m['id'] and r['partner']==p and r['role']==role)
    a,b=Agent(lib),peer(p)
    a.reset(row['seeds'+str(role)],role)
    b.reset(row['seeds'+str(1-role)],1-role)
    env=Engine(m)
    obs=env.reset(row)
    k=kitchen(obs[0])
    frames=[]
    counts=[0]*16
    def frame():
        s,t,u,v,h,c=encode(k,obs[i])
        return [s,t,u,v,list(h),list(c),counts[i]]
    for t in range(400):
        x,y=a.act_batch(obs),b.act_batch(obs)
        if role:x,y=y,x
        frames.append(frame()+[int(x[i]),int(y[i])])
        obs,r,_=env.step(x,y)
        counts=[n+int(v)for n,v in zip(counts,r)]
    assert counts==row['orders']
    frames.append(frame()+[-1,-1])
    print(ver,m['id'],i+1,counts[i],flush=True)
    return json.loads(json.dumps(dict(board=m['grid'],pots=list(k.pots),frames=frames),default=int))
if __name__=='__main__':
    # Each version runs inside its own process, without reusing imported policies.
    with ProcessPoolExecutor(5,max_tasks_per_child=1) as pool:
        rows=list(pool.map(run,[(v,i)for v in ['base','src']for i in range(len(cases))]))
    data=[]
    for j,(n,p,r,i) in enumerate(cases):
        a,b=rows[j],rows[len(cases)+j]
        assert a['board']==b['board'] and a['pots']==b['pots']
        assert a['frames'][0][:7]==b['frames'][0][:7]
        start=next((s for s,(x,y)in enumerate(zip(a['frames'],b['frames']))if x[7+r]!=y[7+r]),None)
        data.append(dict(board=a['board'],pots=a['pots'],peer=p,role=r,episode=i+1,split=start,streams=[a['frames'],b['frames']]))
        print(j,start,[f[-1][6]for f in data[-1]['streams']])
    (root/'data.js').write_text('/* Paired local episodes. Each stream contains states 0 to 400. */\nconst REPLAYS = '+json.dumps(data,separators=(',',':'))+';\n',encoding='utf8')

