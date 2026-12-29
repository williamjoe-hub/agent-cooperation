from lab24 import *
sys.path.insert(0,str(D/'active'))
from learn24 import pgnumbers,pgfile
from core import kitchen
from fitstyle24 import stream,style
from dynamics import initial,encode
from policy_lib import feature_tensor
import argparse,evidence24 as ev
def select(m):
    people=pgfiles(m)
    # Keep local test actors out of the model.
    q=list(reversed([n for n in people if n not in table(m)['pg']]))
    if not q:q=people[-4:]
    q=(q*6)[:6]
    tr=['scratch-0-64','scratch-0-96','scratch-1-64','scratch-1-96','wide-3-120','wide-3-200']
    return q+tr
def setup(m,names):
    o=initial(public()[m],11);grid=np.array(o['objects']).ravel();k=kitchen(o)
    ns=[tuple(pgnumbers(m,n))for n in names]
    A,a,B,b,C,c=[np.stack(d) for d in zip(*ns)]
    A=A.reshape(len(names),len(grid),26,80).transpose(1,2,0,3)
    for f,v in enumerate(grid):
        j={2:11,4:12,6:14,7:15,8:10}.get(int(v))
        if j:a+=A[f,j]
    A[0,25]=A[:,25].sum(0)
    for f,v in enumerate(grid):
        keep={1:{0,1,2,3,4,5,6,7,8,9,18,21,22,23},8:{16,18,20,21},2:{11,18,21,22,23}}.get(int(v),set())
        A[f,[u for u in range(26)if u not in keep and (f!=0 or u!=25)]]=0.
    nets=(A,a,B,b,C,c)
    ref=ev.distributions(k,encode(k,o),1,0,nets)
    for (w,t,d,j,h,r),x in zip(ns,ref):
        z=feature_tensor(o,1).ravel()
        y=np.tanh(np.tanh(z@w+t)@d+j)@h+r
        y=np.exp((y-y.max())*.915);y/=y.sum()
        assert max(abs(y-x))<.00015,(y,x)
    return tuple(np.ascontiguousarray(v,'f2')for v in nets)
def pack(p):
    f={};info={}
    for m in (0,1,4,5,6,7,9):
        names=select(m)
        for k,v in zip('AaBbCc',setup(m,names)):f[f'{m}_{k}']=v
        info[m]=[(n,sha(pgfile(m,n)))for n in names]
        print('packed',m,flush=True)
    np.savez_compressed(p,**f)
    save(p.with_suffix('.json'),dict(code=sha(__file__),data=info,model=sha(p)))
def record(m,tag,p,limit):
    from panelbench24 import classes
    spec=public()[m];k=kitchen(initial(spec,0));nets=ev.load(p,m)
    out=[]
    for q in sorted((D/'records'/tag).glob(f'{m}_*.npz')):
        name=q.stem.split('_',1)[1]
        g=(classes(name) if tag=='outside' else 8 if tag in ('actors','probe') else 7 if not style(name)else style(name)+2)
        with np.load(q)as f:matrix=f['z']
        for i,v in enumerate(matrix):
            for j,tape in enumerate(v[:limit]):
                pred=ev.Bayes()
                old=None;a=4
                for t,(z,b)in enumerate(stream(tape,i,len(k.pots))):
                    if t<=52 or t%4==0:pred.watch(k,old,z,i,a,t,nets)
                    old=z;a=b
                    if t in (12,20,32,44,64,100,158):
                        out.append([m,name,g,i,j,t,pred.examples,*pred.features()])
                    if t>=158:break
    print(tag,m,len(out),flush=True)
    save(D/'features/probe'/f'{tag}_{m}.json',out)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--pack',action='store_true')
    q.add_argument('--maps',type=int,nargs='+',default=[0,7,1,4,6,5,9]);q.add_argument('--n',type=int,default=4)
    q.add_argument('--samples',type=int,default=4)
    c=q.parse_args()
    path=D/'evidence24.npz'
    if c.pack:pack(path)
    for m in c.maps:
        for tag in ('probe',):record(m,tag,path,c.samples)

