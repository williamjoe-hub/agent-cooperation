from flowplan import Routes
from inspect_routes import *
from baseline import mem,avail
import time,gc
if __name__=='__main__':
    W=int(sys.argv[1]); take=int(sys.argv[2]); blend=float(sys.argv[3])
    for fam in FAM[:4]:
        for path in sorted((D/'records').glob(fam+'*.json')):
            while avail()<1100:time.sleep(8)
            r,k,starts,moves=get(path.stem.split('_')[-1])
            m=r['m']
            t=time.perf_counter()
            i=min(range(16),key=lambda x:len(r['orders'][x]))
            net=Routes(k,blend,take)
            init=time.perf_counter()-t
            z=starts[i]
            h=375
            for a,b in moves[i][:400-h]:z,_=step(k,z,a,b)
            t=time.perf_counter()
            best,p=net.search(z,h,W)
            dur=time.perf_counter()-t
            val=0
            for a,b in p:z,d=step(k,z,a,b);val+=d
            print(m,i,'base',len(r['orders'][i]),r['orders'][i][-1],'best',val,25+len(p),'time',round(init,3),round(dur,3),net.expand.cache_info().misses,mem(),flush=True)
            del net;gc.collect()

