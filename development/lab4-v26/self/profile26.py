"""Microbenchmark independent static tables from a common material graph."""
from thin26 import *
from sparse26 import Flow
import statistics

def profile(j,name,cap=440000):
    k,row,spec,a=family(j)
    s=next(s for s,n in lines(k).items()if n==name)
    t=time.process_time()
    net=Flow(k,s,cap=cap)
    tc=time.process_time()
    net.expand(cap)
    te=time.process_time()
    if net.failed or not net.closed:
        print(j,name,'failed',flush=True);return
    net.prepare()
    tp=time.process_time()
    n=len(net.states);lev=[]
    for rows,indices,weight,low in net.levels:
        lev.append((rows,indices.T.copy(),weight.T.copy(),low))
    print(j,name,'n',n,'e',len(net.links),'mem',mem(),'construct',round(tc-t,3),'expand',round(te-tc,3),'prepare',round(tp-te,3),flush=True)
    table=net.table
    benchmark=[]
    for rep in range(6):
        idx=rep%3
        table[1:]=9999
        start=time.process_time()
        for remaining in range(1,15):
            cur=table[remaining]
            both=table[remaining-1:remaining+1].reshape(-1)
            if idx==0:
                for rows,indices,weight,low in net.levels:
                    values=np.minimum.reduceat(both[indices]+weight,low,axis=0)
                    np.minimum(values,9999,out=values)
                    cur[rows]=values
            elif idx==1:
                for rows,indices,weight,low in lev:
                    values=np.minimum.reduceat(both[indices]+weight,low,axis=1)
                    np.minimum(values,9999,out=values)
                    cur[rows]=values.T
            else:
                for rows,indices,weight,low in lev:
                    values=np.minimum.reduceat(np.take(both,indices,mode='clip')+weight,low,axis=1)
                    np.minimum(values,9999,out=values)
                    cur[rows]=values.T
        benchmark.append((idx,round(time.process_time()-start,3),int(table[14].sum())))
    print('bench',j,benchmark,mem(),flush=True)
if __name__=='__main__':
    for p in sys.argv[1:]:
        j,n=p.split('_');clear();power()
        profile(int(j),n)

