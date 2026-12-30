"""Screen shared option policies on disjoint development kitchens and response streams."""
from menubase29 import *
from worldscore29 import data,prefix,area,skew,costs,critical
import argparse
MODE={0:(0.,0.),1:(1.,0.),2:(.65,.21),3:(.8,0.),4:(1.35,.12),5:(.5,0.),6:(1.,.8)}
def net(label):
    name=label.rstrip('0123456789');step=label[len(name):]
    desc=read(BUILD/'nets'/name/'current.json')
    a=desc['config']
    teacher=original(a['load'])
    assert sha(AC/(a['load']+'.npz'))==desc['teacher']
    path=BUILD/'nets'/name/('net'+step+'.npz')
    assert sha(path)==desc['checkpoints'][step]
    with np.load(path)as z:p=tr.joined(z[k]for k in 'AaBbCcDd')
    return tr.joined(teacher),p,sha(path)
def run(a):
    dll=library()
    jobs={n:net(n)for n in a.nets}
    path=WORK/'studies'/'menustudy'/a.study;path.mkdir(exist_ok=True,parents=True)
    total=48 if a.study=='survey'else 40
    for r in (a.maps or list(range(total)))[a.offset::a.mod]:
        nominal=([1,2,4,0][r%4] if a.study=='survey'else[4,2,1,0,3][r%5])
        if nominal not in a.family:continue
        todo=[(name,f,t,d,path/f'{r}-{name}x{d}-{f}-{t}.npz')for name in jobs for f in a.view for t in a.begin for d in a.mode if not (path/f'{r}-{name}x{d}-{f}-{t}.npz').is_file()]
        if not todo:continue
        budget(a.guard)
        start=time.perf_counter()
        m,spec,k,partners,hz,ids,u=data(a.study,r)
        n=len(hz);base=hz[:,:,10].sum(1)
        enable(dll,config(spec,partners))
        template=path/f'{r}-scene.npz'
        op=(hz[:,:,18]==0).argmax(1)+1;op[hz[:,-1,18]==1]=400
        if not template.exists():
            pre=WORK/'studies'/'geo'/a.study/f'{r}-scene.npz'
            if pre.exists():
                template.write_bytes(pre.read_bytes())
            else:
                metrics,chosen=prefix(k,hz,ids)
                avoid=area(k)==2 and skew(k)and min(x[1]for x in costs(k)[3])<8
                np.savez_compressed(template,ids=ids,metrics=metrics,chosen=chosen,base=base,opening=op,m=m,
                    area=area(k),critical=critical(k),skip=avoid,costs=np.array(costs(k)[3]),hash=spec['map_hash'])
        info=np.load(template);chosen=info['chosen']
        assert str(info['hash'])==spec['map_hash'] and np.array_equal(ids,info['ids']) and np.array_equal(base,info['base'])
        end=np.zeros((n,6),'i2')
        form={f:tuple(np.ascontiguousarray(x,'i')for x in frames(k,f))for f in a.view}
        first=True;gain=[]
        for name,f,begin,method,dst in todo:
            vec,p,ref=jobs[name];frame=form[f]
            dll.forms29(len(frame[0]),*(x.ctypes.data for x in (*frame,vec)))
            scale,slope=MODE[method]
            def resume():
                ret=dll.sharedReplay(n,ids.ctypes.data,u.ctypes.data,hz.ctypes.data,p.ctypes.data,end.ctypes.data,None,scale,slope)
                assert 0<=ret<max(9,n*.3),(ret,r)
            if first:
                resume()
                assert np.array_equal(end[:,0],base)
                first=False
            ids[:,2]=chosen if not begin else np.maximum(begin,op)
            resume()
            np.savez_compressed(dst,ref=ref,res=end,delta=end[:,0]-base,at=ids[:,2])
            gain.append((int((end[:,0]-base).sum()),name,f,begin,method))
        print(a.study,r,spec['family'],area(k),n,int((chosen<400).sum()),'base',int(base.sum()),'best',max(gain),len(gain),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    ar=argparse.ArgumentParser()
    ar.add_argument('study',choices=['survey','dev']);ar.add_argument('nets',nargs='+')
    ar.add_argument('--maps',nargs='+',type=int)
    ar.add_argument('--view',nargs='+',type=int,default=[1])
    ar.add_argument('--family',nargs='+',type=int,default=[0,1,2,4])
    ar.add_argument('--begin',nargs='+',type=int,default=[11,0])
    ar.add_argument('--mode',nargs='+',type=int,default=[1,2])
    ar.add_argument('--offset',type=int,default=0);ar.add_argument('--mod',type=int,default=1)
    ar.add_argument('--guard',type=int,default=2410)
    run(ar.parse_args())

