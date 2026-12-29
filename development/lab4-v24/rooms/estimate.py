"""Compare navigation models using only visible events within a development episode."""
from bench import D,L,initial,public,kitchen
from likelihood24 import Est
from sense24 import Style,load
import numpy as np,json,sys
from pathlib import Path
M=D.parent/'multi'
def models():
    rows=(M/'fit2.text').read_text().splitlines()[314:]
    assert len(rows)==84
    out=[]
    for kind in range(2):
        group=[]
        for j in range(6):
            idx=7*(kind*6+j)
            h,w,tmp,noise=rows[idx].split()
            sizes=((118,int(h)),int(h),(int(h),int(w)),int(w),(int(w),22),22)
            network=tuple(np.fromstring(line,'f',sep=' ').reshape(shape)for line,shape in zip(rows[idx+1:idx+7],sizes))
            group.append((network,float(tmp),float(noise)))
        out.append(tuple(group))
    src=np.fromfile(M/'fit2.bin','f').reshape(6,-1)
    group=[]
    for row in src:
        network=[];p=0
        for shape in ((151,80),80,(80,48),48,(48,6),6):
            n=int(np.prod(shape))
            network.append(row[p:p+n].reshape(shape).copy())
            p+=n
        assert p+2==len(row)
        group.append((tuple(network),float(row[-2]),float(row[-1])))
    out.append(tuple(group))
    return out
def report(style:Style,estimate:Est):
    return [*estimate.cum,*style.prob,*style.lp,*style.loss]
def inspect(file,c,k,net):
    path=c/(file.name.split('.t')[0]+'.e'+file.stem[-1]+'.json')
    if path.is_file():return json.loads(path.read_bytes())
    role=int(file.stem[-1])
    results=[]
    for traj in json.loads(file.read_bytes()):
        est=Est(net);sty=Style(load(L/'sense24.npz'))
        prev=last=None;rows=[]
        for t,(s,q,h,g,ps,it,u,v,n,tag,pb,like) in enumerate(traj):
            z=(*((q,s,g,h) if role else (s,q,h,g)),tuple(ps),tuple(tuple(a)for a in it))
            if t and (t<90 or t%3==1):
                est.obs(k,prev,z,role,last,t)
            sty.update(k,z,role);sty.sent(u)
            prev=z;last=u
            if t in (14,29,44,79,125,199,279,379):
                rows.append([t,est.n,report(sty,est),like])
        results.append(rows)
    c.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(results,indent=1))
    return results
def summary(tag,mode,*names):
    k=kitchen(initial(public()[9],3))
    g=D/tag
    c=D/('evidence-'+tag)
    net=models()
    for name in names:
        rows=[]
        for path in g.glob(name+'-'+mode+'.t*.json'):rows+=inspect(path,c,k,net)
        if not rows:continue
        print(name,len(rows),flush=True)
        for j in (1,4,7):
            t,n=rows[0][j][:2]
            data=np.asarray([rs[j][2] for rs in rows])
            old=np.asarray([rs[j][3] or [0]*6 for rs in rows])
            pred=np.bincount(np.argmax(data[:,:6],axis=1),minlength=6)
            pred_old=np.bincount(np.argmax(old,axis=1),minlength=6)
            print(t,round(float(data[:,12].mean()),2),pred_old.tolist(),'->',pred.tolist(),np.round(np.mean(data[:,3:6],axis=0)/max(1,n),2).tolist(),flush=True)
if __name__=='__main__':summary(*sys.argv[1:])
