from assay import *
sys.path[:0]=[str(D),str(R/'candidates/delta/src')]
from types import SimpleNamespace
from core import kitchen
from dynamics import initial
import specialist24,decide24,tracker24,sense24,identify24,flight24

def panel(k,tr):
    root=R/'candidates/delta/src'
    e=SimpleNamespace(k=k,root24=root,role=0,profile24=identify24.read(root/'profile24.npz'))
    e.record24=w=specialist24.Record()
    e.sense24=s=sense24.Style(sense24.load(root/'sense24.npz'))
    e.track24=r=tracker24.Trace()
    rows=[]
    for t,line in enumerate(tr):
        a,b,h,g,ps,it,u,v,*tail=line
        z=(a,b,h,g,tuple(ps),tuple(map(tuple,it)))
        r.watch(k,z,0,s);s.update(k,z,0);w.observe(e,9)
        p=flight24.profile(e,s,r)
        if t in(8,12,16,20,26,32,40,50,60,75,100,140,200,260,320,380):
            x=r.fit.cum
            n=max(1,r.fit.n)
            rows.append([t,min(s.loss)/t,max(x[:3])/n,max(x[3:])/n,s.prob[6],sum(p[4:]),p[5],*w.stat.features(),w.fed,w.held,w.takes,w.sold,w.active/t,w.since])
        s.sent(u)
    return rows
def gather(tag,mode,names):
    k=kitchen(initial(public()[9],1))
    for name in names:
        rows=[]
        for i in (0,1):
            f=D/tag/(name+'-'+mode+f'.t{i}.json')
            if not f.exists():continue
            for tr in read(f):rows.append(panel(k,tr))
        if rows:
            a=np.array(rows,dtype=np.float32)
            f=D/tag/(name+'-'+mode+'.panel.npy')
            np.save(f,a)
            p=np.mean(a[:,7:,:],axis=(0,1))
            print(name,len(rows),p[1:14].round(3),flush=True)
if __name__=='__main__':
    gather('troupe','delta',RULE+BC)
    gather('gallery','delta',WARM)

