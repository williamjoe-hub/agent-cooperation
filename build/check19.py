"""Cross-check C++ transitions, features and deployed actions against the Python simulator."""
from fit19 import *
import tasks18,io,drive19
from dynamics import step
if __name__=='__main__':
    (D/'trunk19.h').write_text((D/'shield19.cpp').read_text(encoding='utf-8-sig').split('int main(')[0],encoding='utf8')
    exe=compile_policy('check19')
    uniform=makepool()
    report={}
    jobs=[('9','guard9-3800'),('open','hallopen-3200'),('multiroom','hallmultiroom-3200')]
    for m,ident in jobs:
        raw=D/'train'/(ident+'.raw')
        if m.isdigit():inputs=prepare(m,uniform)
        else:inputs=('1\n'+makeboard(generate(m,463154))+'\n'+uniform+'\n').encode()
        data=subprocess.check_output([str(exe),str(raw)],input=inputs)
        data=np.loadtxt(io.BytesIO(data))
        spec=public()[int(m)]if m.isdigit()else generate(m,463154)
        k=kitchen(initial(spec,1));net=drive19.weights(np.fromfile(raw,'f'))
        max1=max2=0.;neq=0
        for row in data:
            n,t,s,q,a,b,d,ns,nq,nx,ny,u,v=map(int,row[:13])
            i=n%2
            if t==0:
                z=((q,s) if i else (s,q))+(1,1,(23,)*len(k.pots),())
                hist=tasks18.Journal()
            hist.update(k,z,i)
            X,B,F=tasks18.features(k,z,i,hist,t)
            p,_,_=drive19.logits(k,z,i,t,hist,[net])
            ca,cb,cg,cc,cd,_,share,_=tasks18.shelves(k,s,q,z[4],z[5])
            e=np.zeros(128,'f')
            if s//4<64:e[s//4]=1
            if q//4<64:e[64+q//4]=1
            extra=[drive19.turn(k,s,q,f) for f in (ca,cb,cg,*k.pots,cc,cd,share)]
            X=np.concatenate([X,e,np.array(extra,'f').ravel()])
            max1=max(max1,float(np.max(abs(X-row[28:]))))
            max2=max(max2,float(np.max(abs(p-row[13:28]))))
            if max1>1.e-4 or max2>.002:raise RuntimeError((m,n,t,z,max1,max2,np.flatnonzero(abs(X-row[28:])>.0001),p,row[13:28]))
            hist.job=int(p.argmax())
            neq+=int(tasks18.walk(k,s,z[4],hist.job,F[hist.job])!=a)
            hist.sent(a)
            z,inc=step(k,z,*((b,a)if i else(a,b)))
            assert (ns,nq,nx,ny,d)==(z[i],z[1-i],z[i+2],z[3-i],inc) and z[4]==(u,v)[:len(k.pots)]
        m=ident
        report[m]=dict(n=len(data),features=max1,logits=max2,disagree=neq)
        print(m,report[m],flush=True)
    save(R/'logs'/'taskscheck.json',report)


