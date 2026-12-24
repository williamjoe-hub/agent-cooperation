"""Cross-check C++ transitions, features and deployed actions against the Python simulator."""
from conveyor17 import *
import shelves17,io
from dynamics import step
if __name__=='__main__':
    (D/'dockcore17.h').write_text((D/'supply17.cpp').read_text(encoding='utf-8-sig').split('int main(')[0],encoding='utf8')
    exe=compile_policy('checkshelf17')
    uniform=makepool()
    report={}
    jobs=[(m,net.replace('#',m)) for net in sys.argv[1:]for m in ['2','8','handoff']]
    for m,ident in jobs:
        raw=D/'train'/(ident+'.raw')
        if m.isdigit():inputs=prepare(m,uniform)
        else:inputs=('1\n'+makeboard(generate(m,463154))+'\n'+uniform+'\n').encode()
        data=subprocess.check_output([str(exe),str(raw)],input=inputs)
        data=np.loadtxt(io.BytesIO(data))
        spec=public()[int(m)]if m.isdigit()else generate(m,463154)
        k=kitchen(initial(spec,1));net=shelves17.load(np.fromfile(raw,'f'))
        max1=max2=0.;neq=0
        for row in data:
            n,t,s,q,a,b,d,ns,nq,nx,ny,u,v=map(int,row[:13])
            i=n%2
            if t==0:
                z=((q,s) if i else (s,q))+(1,1,(23,)*len(k.pots),())
                hist=shelves17.Watch()
            hist.update(k,z,i)
            X,B,moves=shelves17.encode17(k,z,i,hist,t)
            p=B+shelves17.logits(X,net)
            max1=max(max1,float(np.max(abs(X-row[29:]))))
            max2=max(max2,float(np.max(abs(p-row[13:29]))))
            if max1>1.e-4 or max2>.002:raise RuntimeError((m,n,t,z,max1,max2,np.flatnonzero(abs(X-row[29:])>.0001),p,row[13:29]))
            hist.prev17=int(np.argmax(p))
            neq+=int(moves[hist.prev17]!=a)
            hist.sent(a)
            z,inc=step(k,z,*((b,a)if i else(a,b)))
            assert (ns,nq,nx,ny,d)==(z[i],z[1-i],z[i+2],z[3-i],inc) and z[4]==(u,v)[:len(k.pots)]
        m=ident
        report[m]=dict(n=len(data),features=max1,logits=max2,disagree=neq)
        print(m,report[m],flush=True)
    save(R/'logs'/'shelfcheck.json',report)
