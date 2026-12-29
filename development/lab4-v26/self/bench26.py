"""Exact table equivalence and CPU timings for the compact solver."""
from wake26 import *
from sparse26 import Flow
import cadence24 as cc
import packed25 as pp
import solve26 as ss
import importlib.util
def legacy(name,p):
 spec=importlib.util.spec_from_file_location(name,p)
 mod=importlib.util.module_from_spec(spec)
 spec.loader.exec_module(mod)
 return mod
oldc=legacy('prior_layout',WORK/'balanced'/'cadence24.py')
oldp=legacy('prior_packed',BASE/'packed25.py')
def timed_call(op,*a):
 t=time.process_time();r=op(*a);return r,round(time.process_time()-t,4)
def check(j):
 k,row,spec,A=dataset(j)
 if k.bridge:return
 gc.set_threshold(24000,10,10)
 layout=cc.Layout(k);layout.connect()
 s,e,p=layout.states,layout.edges,layout.ptr
 (ref,policy),first=timed_call(oldc.solve,s,e,p)
 (tab,ptr),second=timed_call(cc.solve,s,e,p)
 assert np.array_equal(ref,tab),(ref.shape,tab.shape)
 assert np.array_equal(p,ptr[:-1]) and ptr[-1]==len(e)
 for i in range(0,len(s),max(1,len(s)//300)):
    for count in range(1,len(ref),3):
        for r in (0,1):
            due=int(tab[count,i,r])
            if due>400:continue
            for v in range(ptr[i],ptr[i+1]):
                _,dest,paid,d,change=e[v].tolist()
                if r and not d:continue
                if d+int(tab[count-paid,dest,r^change])==due:
                    assert policy[count,i,r]==v
                    break
            else:raise AssertionError(('not found',j,i,count,r,due))
 print('layout',j,len(s),len(e),len(ref),first,second,mem(),flush=True)
 del layout,s,e,p,ref,policy,tab,ptr
 clear();power()
 cfg=names(k)['pair_oos']
 net=Flow(k,cfg,cap=231000)
 net.expand(net.cap)
 if net.failed:return
 def simulate(impl):
    net.table=None;net.ready=False;net.levels=None
    impl.Factory.prepare(net)
    impl.Factory.solve(net,31)
    return net.table[:net.solved+1]
 a,t1=timed_call(simulate,oldp)
 b,t2=timed_call(simulate,pp)
 assert np.array_equal(a,b),(a.shape,b.shape)
 print('factory',j,len(net.states),len(net.links),len(a),t1,t2,mem(),flush=True)
if __name__=='__main__':
 print(cc.__file__,pp.__file__,flush=True)
 for j in map(int,sys.argv[1:]):
    clear();power();check(j)

