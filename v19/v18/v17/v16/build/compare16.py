from train16 import *
import event16
from dynamics import step
if __name__=='__main__':
    (D/'core16.h').write_text((D/'ppo16.cpp').read_text(encoding='utf-8-sig').split('int main(')[0],encoding='utf8')
    exe=compile_policy('compare16')
    uniform=makepool()
    report={}
    for name in sys.argv[1:]:
        files=sorted((D/'train').glob(name+'.raw'))
        assert files
        for raw in files:
            m=read(raw.with_suffix('').parent/(raw.stem.split('-')[0]+'.json'))['trainee'] if (raw.parent/(raw.stem.split('-')[0]+'.json')).exists() else raw.stem.split('-')[0].lstrip('eventjoige')
            if 'geo' in raw.stem:m=raw.stem.split('-')[0][3:]
            spec=public()[int(m)]if m.isdigit()else generate(m,5538652)
            inputs=('1\n'+makeboard(spec)+'\n'+uniform+'\n').encode()
            data=subprocess.check_output([str(exe),str(raw)],input=inputs).splitlines()
            k=kitchen(initial(spec,1));net=event16.weights(np.fromfile(raw,'f'))
            max1=max2=0.;neq=tasks=0
            for line in data:
                row=np.fromstring(line.decode(),sep=' ')
                n,t,s,q,a,b,d,ns,nq,nx,ny,u,v,dt,job,f=map(int,row[:16])
                i=n%2
                if t==0:
                    z=((q,s) if i else (s,q))+(1,1,(23,)*len(k.pots),())
                    r=event16.Record()
                r.update(k,z,i)
                assert (dt==0)==(r.goal is None),(m,n,t,dt,r.goal,z)
                if dt==0:
                    X,B,F=event16.features(k,z,i,r,t)
                    p=B+event16.score(X,net)
                    max1=max(max1,float(np.max(abs(X-row[25:]))))
                    max2=max(max2,float(np.max(abs(p-row[16:25]))))
                    if max1>1.e-4 or max2>.002:raise RuntimeError((m,n,t,z,max1,max2,np.flatnonzero(abs(X-row[25:])>.0001),p,row[16:25]))
                    neq+=int(np.argmax(p)!=job)
                    assert F[job]==f
                    tasks+=1
                    if f>=0:r.goal=f;r.duration=0
                if f>=0:r.duration+=1
                assert a==(job if f<0 else event16.move(k,z,i,f))
                r.sent(a)
                z,inc=step(k,z,*((b,a)if i else(a,b)))
                assert (ns,nq,nx,ny,d)==(z[i],z[1-i],z[i+2],z[3-i],inc) and z[4]==(u,v)[:len(k.pots)]
            report[raw.stem]=dict(n=len(data),tasks=tasks,features=max1,logits=max2,disagree=neq)
            print(raw.stem,report[raw.stem],flush=True)
    save(R/'logs'/'equivalence.json',report)

