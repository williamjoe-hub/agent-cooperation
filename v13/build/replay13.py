"""Reproduce two paired episodes from the new ring with an extra zero."""
from lab13 import *
from tempfile import TemporaryDirectory
import subprocess
def replay(which):
    log=read(P12/'logs'/'src-fresh.json')
    archive=R/'base/oj.zip' if which=='base' else R/'oj.zip'
    assert sha(archive)==(log['archive'] if which=='base' else freeze(R/'src'))
    spec=next(m for m in log['maps'] if m['id']=='ring-1225303')
    row=next(r for r in log['rows'] if r['map']==spec['id'] and r['partner']=='runner' and r['role']==0)
    with TemporaryDirectory()as d:
        with zipfile.ZipFile(archive)as z:z.extractall(d)
        sys.path.insert(0,d)
        from submission import Agent
        from arena.engine import Engine
        from core import kitchen
        from dynamics import encode
        assert Path(sys.modules['submission'].__file__).resolve().parent==Path(d).resolve()
        a,b=Agent(d),peer('runner')
        a.reset(row['seeds0'],0);b.reset(row['seeds1'],1)
        env=Engine(spec)
        obs=env.reset(row)
        k=kitchen(obs[0])
        frames=[[]for _ in obs];counts=np.zeros(16,dtype=int)
        for t in range(400):
            x,y=a.act_batch(obs),b.act_batch(obs)
            new,r,_=env.step(x,y)
            counts+=np.array(r,dtype=int)
            for i,o in enumerate(obs):
                frames[i].append([*encode(k,o),x[i],y[i],int(r[i])])
            obs=new
        if which=='base':assert counts.tolist()==row['orders']
        save(D/f'{which}-ring.tmp',dict(sha=sha(archive),map=spec,counts=counts.tolist(),frames=frames))
if __name__=='__main__':
    if len(sys.argv)>1:replay(sys.argv[1])
    else:
        for v in ['base','src']:
            subprocess.run([sys.executable,'-E','-B',str(Path(__file__).resolve()),v],check=True)
        a,b=[read(D/f'{v}-ring.tmp')for v in ('base','src')]
        assert a['map']==b['map']
        delta=np.subtract(b['counts'],a['counts'])
        rec=[]
        print(a['counts'],b['counts'])
        for i in sorted({8,int(delta.argmin()),int(delta.argmax())}):
            left,right=[p['frames'][i]for p in (a,b)]
            assert left[0][:6]==right[0][:6]
            start=next((t for t in range(400) if left[t][6]!=right[t][6]),400)
            for x in (left,right):
                events=[t for t in range(399) if x[t][4]!=x[t+1][4]]
                print(i,start,sum(r[-1]for r in x),len(events),max(np.diff([0]+events+[400])),x[-1][:6])
            rec.append(dict(index=i,start=start,frames=[left,right]))
        save(R/'logs/replay.json',dict(archives=[a['sha'],b['sha']],map=a['map'],role=0,peer='runner',counts=[a['counts'],b['counts']],episodes=rec))

