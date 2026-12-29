"""Navigation imitation peers for training only. Demonstrations use public boards and a separate seed stream."""
from lab25 import *
from core import Controller,kitchen
from cross import predict
from dynamics import initial,encode,decode,step
sys.path.append(str(L/'team/release'))
from neural_partner import feature
import argparse
SUB=D/'students'
def learn(c):
    v=c.v;d=SUB/str(v)
    if (d/'done.json').exists():return
    d.mkdir(parents=True,exist_ok=True)
    guard(c.guard)
    seed=35211923+v*72563
    r=np.random.default_rng(seed)
    ratio=(.20,.81,.51,.98,.04,.62,.3,.78,.95,.17)[v%10]
    noise=(.056,.145,.08,.039,.11,.097,.062)[v%7]
    maps=public()
    start=time.perf_counter()
    x=np.empty((len(maps)*800*c.n,151),'f');y=np.zeros(len(x),'i');a=0
    hist=[]
    for m,spec in enumerate(maps):
        if available()<3500:guard(c.guard-600)
        for j in range(c.n):
            s=seed+m*503+j
            o=initial(spec,s)
            if j%2:o['players'].reverse()
            k=kitchen(o);z=encode(k,o)
            ctrl=Controller(int(r.integers(6)),v%7!=2 or j%3!=0,v%4!=3 or j%2==0,s)
            joint=r.random()<ratio
            pref=int(r.integers(3))
            track=r.integers(3,size=2)
            same=v%3!=0
            bad=r.random((400,2))<r.uniform(.005,noise)
            alt=r.integers(5,size=(400,2))
            us=r.random((400,2))<(.035 if j%3 else .18)
            total=0
            for t in range(400):
                a1=ctrl.pair(decode(k,z,t));a2=[predict(k,z,i,pref if same else int(track[i])) for i in (0,1)]
                for i in (0,1):
                    x[a]=feature(k,z,i,t);y[a]=a1[i]if joint else a2[i];a+=1
                aa=[int(alt[t,i])if bad[t,i]else(a1 if joint!=us[t,i]else a2)[i] for i in (0,1)]
                z,reward=step(k,z,*aa);total+=reward
            hist.append(int(total))
        print(v,m,'mean',round(np.mean(hist[-c.n:]),2),'s',round(time.perf_counter()-start,1),flush=True)
    def params(p,q,fac=1.34):return [r.normal(0,fac/math.sqrt(p),size=(p,q)).astype('f'),np.zeros(q,'f')]
    w=params(151,80)+params(80,48)+params(48,6,.72)
    avg=[p*0 for p in w];var=[p*0 for p in w]
    h=0;records=[];out={}
    for epoch in range(c.epochs):
        if available()<3500:guard(c.guard-550)
        order=r.permutation(a);total=0
        for b0 in range(0,a,384):
            I=order[b0:b0+384];u=x[I]
            l=np.maximum(u@w[0]+w[1],0)
            m=np.maximum(l@w[2]+w[3],0)
            z=m@w[4]+w[5]
            total+=np.count_nonzero(z.argmax(1)==y[I])
            val=np.exp(z-z.max(1,keepdims=True));val/=val.sum(1,keepdims=True)
            val[np.arange(len(I)),y[I]]-=1;val/=len(I)
            dm=(val@w[4].T)*(m>0)
            dl=(dm@w[2].T)*(l>0)
            h+=1
            rate=.00335*(.24+.76*(1.-epoch/c.epochs))*math.sqrt(1.-.999**h)/(1.-.9**h)
            for ix,grad in enumerate((u.T@dl,dl.sum(0),l.T@dm,dm.sum(0),m.T@val,val.sum(0))):
                avg[ix]*=.90;avg[ix]+=.10*grad;var[ix]*=.999;var[ix]+=.001*grad**2
                w[ix]-=rate*avg[ix]/(np.sqrt(var[ix])+1.e-7)
        records.append(total/a)
        if epoch+1 in (8,15,c.epochs):
            dest=d/f'net{epoch+1}.npz';np.savez_compressed(dest,**dict(zip('AaBbCc',w)))
            out[epoch+1]=sha(dest);print('fit',v,epoch+1,round(total/a,4),flush=True)
    save(d/'done.json',dict(v=v,seed=seed,joint=ratio,noise=noise,n=c.n,episodes=hist,records=records,digests=out,source=sha(__file__),elapsed=time.perf_counter()-start))
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('ids',type=int,nargs='+');q.add_argument('--guard',type=int,default=5000);q.add_argument('--n',type=int,default=14);q.add_argument('--epochs',type=int,default=24)
    c=q.parse_args()
    for c.v in c.ids:learn(c)

