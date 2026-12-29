from agents23 import *
from signals23 import Trace
def play(task):
    m,name,g=task
    with np.load(D/'train'/f'witness{m}.npz')as f:oracle=f['keys'],f['prob']
    folder=D/'learn'
    spec=public()[m];k=kitchen(initial(spec,0))
    a=Agent(R/'base')
    X=[]
    turns=6 if m!=0 or g!=3 else 12
    for i in (0,1):
        seeds=[1123191+1179*m+h for h in range(turns)]
        a.reset([s+i+1 for s in seeds],i)
        b=actor(name,str(m),[s+2-i for s in seeds],1-i)
        obs=[initial(spec,s)for s in seeds]
        for o in obs[1::2]:o['players'].reverse()
        z=[encode(k,o) for o in obs]
        rec=[Trace()for o in obs]
        for t in range(176):
            u,v=a.act_batch(obs),b.act_batch(obs)
            if i:u,v=v,u
            for j,r in enumerate(rec):
                r.observe(k,z[j],i,oracle)
                if t>=8 and t%4==0:X.append(r.vector23(m))
                r.sent(v[j] if i else u[j])
                z[j],_=step(k,z[j],u[j],v[j])
                obs[j]=decode(k,z[j],t+1)
    np.savez(folder/f'{m}-{name}.npz',X=np.asarray(X,'f'),y=np.full(len(X),g,'i'))
    print(m,name,len(X),flush=True)
if __name__=='__main__':
    jobs=[]
    for m in (0,1,4,6,7,5,9):
        for g,names in enumerate([['balanced','delivery','patient'],['olive','clay','luna','coral'],['pine','sky','indigo'],['v223','v224']if m==0 else ['pg0','hist0','recent0','v220']+([]if m in (5,6)else['hist1','recent2'])]):
            jobs.extend((m,n,g)for n in names)
    (D/'learn').mkdir(exist_ok=True)
    with ProcessPoolExecutor(5)as pool:list(pool.map(play,jobs,chunksize=1))

