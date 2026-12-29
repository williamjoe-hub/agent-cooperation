"""Replay all valid starts, resolving the libraries through the production code."""
from packfive26 import *
def main():
    path=WORK/'five.npz';new=coord.load_library(path)
    stats={}
    for i in (3,5):
        power();k,libs=lookup(i);_,grid=public(i)
        Q,A,R=read(i);updates=[];hist=Counter();timings=[]
        for index,(a,b)in enumerate(Q.tolist()):
            if index and index%2048==0:print('progress',i,index,flush=True);power()
            z=(a,b,1,1,(23,)*len(k.pots),())
            prev=plan(k,z,libs)
            old=tuple(divmod(v,6)for v in A[index].tolist())
            assert prev[:400]==old[:len(prev[:400])],(i,index)
            before=time.process_time()
            nxt=routes10.improve(k,z,prev,new[grid])
            timings.append(time.process_time()-before)
            oldscore=int((R[index]<=400).sum())
            changed=next((j for j,(u,v)in enumerate(zip(old,nxt))if u!=v),400)
            if nxt is prev:
                hist[oldscore,oldscore,400]+=1;continue
            now=0
            for x,y in nxt[:400]:
                z,r=step(k,z,x,y);now+=r
            assert now>oldscore and changed>=(14 if i==3 else 30)
            hist[oldscore,now,changed]+=1
            updates.append((a,b,oldscore,now,changed))
        info=dict(total=len(A),improved=len(updates),buckets=[list(x)+[v]for x,v in hist.items()],worst=max(timings),cpu=sum(timings))
        print(i,info,flush=True)
        stats[i]=info
    stats['digest']=hashlib.sha256(path.read_bytes()).hexdigest()
    (WORK/'publishable-public.json').write_text(json.dumps(stats,indent=1))
if __name__=='__main__':main()

