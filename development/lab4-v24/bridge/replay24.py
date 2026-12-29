"""Exact paired replay against frozen state history; used to estimate policy changes after departure."""
from bench24 import *
class Atlas:
    def __init__(self,code):
        with (D/f"{code}.codes").open("rb")as f:
            x,y=np.fromfile(f,'i4',count=2)
            self.x,self.y=np.fromfile(f,'i4').reshape(2,512,10)
        self.slot=None
        if code[0] in ('c','d','e','f'):
            self.slot=11 if code[2]=='0'else 15
            self.xstep=x
            x*=3
        self.book=np.memmap(D/f"{code}.actions",'uint8',mode='r').reshape((-1,x,y,24,24))
        self.n=len(self.book)
    def __call__(self,z,i,t):
        s,q=self.x[z[i],z[2+i]],self.y[z[1-i],z[3-i]]
        if self.slot is not None:s+=(dict(z[5]).get(self.slot,1)//2)*self.xstep
        return int(self.book[min(399-t,self.n-1),s,q,*z[4]])
def two(sides):
    return [Atlas(x)if x else None for x in sides]
def counter(data,policies,skip_role=None,save_trace=False,factory=None):
    m=data['m'];spec=data['map'];n=data['n'];seed=data['seed'];peer=data['peer']
    k=kitchen(initial(spec,0))
    out=[]
    for i in (0,1):
        seeds=[seed+7133*l for l in range(n)]
        b=partner(peer,m,[s+2-i for s in seeds],1-i)
        obs=[initial(spec,s)for s in seeds]
        for o in obs[1::2]:o["players"].reverse()
        z=[encode(k,o)for o in obs]
        logs=data["traces"][i*n:i*n+n];counts=[0]*n;swaps=[0]*n
        left=[(state[i]//4)%k.w<k.w//2 for state in z]
        candidate=[policies[1-side] if i!=skip_role else None for side in left]
        if factory:candidate=[factory(k,1-side,i,j)for j,side in enumerate(left)]
        newtr=[[] for _ in z]
        for t in range(400):
            bp=b.act_batch(obs)
            for j,q in enumerate(z):
                record=logs[j][t];pol=candidate[j]
                if not pol or not t or logs[j][t-1][-1]:
                    assert record[7-i]==bp[j] and list(q[:4])==record[:4] and list(q[4])==record[4]
                    a=record[6+i]
                else:
                    a=pol(q,i,t)
                    if a is None:
                        assert record[7-i]==bp[j] and list(q[:4])==record[:4] and list(q[4])==record[4]and not swaps[j]
                        a=record[6+i]
                    else:swaps[j]+=1
                x,y=(bp[j],a) if i else (a,bp[j])
                if save_trace:newtr[j].append(q+(int(x),int(y),int(record[-1])))
                z[j],inc=step(k,q,x,y);counts[j]+=inc
                obs[j]=decode(k,z[j],t+1)
        for j,r in enumerate(data['runs'][i*n:i*n+n]):
            out.append(dict(peer=peer,old=r['score'],new=counts[j],idx=j,role=i,left=r['left'],active=r['active'],applied=swaps[j],trace=newtr[j]))
    return out
def summarize(rows):
    def summary(rows):
        a,b=np.array([(r["old"],r["new"])for r in rows]).T
        return [len(rows),int(a.sum()),int(b.sum()),round((b-a).mean(),4),int((b>a).sum()),int((b<a).sum()),int((a==0).sum()),int((b==0).sum())]
    return [summary(rows)]+[summary([t for t in rows if t["left"]==r]) for r in (1,0)]
def run(tag,groups,n,policies,trace=False):
    for group in groups:
        rows=[]
        for job in jobs(group,"3",n):
            start=time.time()
            data=cached(*job,None,True)
            trial=counter(data,policies,save_trace=trace)
            if trace:
                with gzip.open(D/f"trace-{tag}-{job[1]}.json.gz","wt")as f:json.dump(trial,f,default=int)
            for row in trial:row.pop("trace")
            rows.extend(trial)
            print(job[1],summarize(trial)[1:],round(time.time()-start,2),flush=True)
        print(group,summarize(rows),flush=True)
        save(D/f"{tag}-{group}.json",dict(archive=BASE,rows=rows))
if __name__=='__main__':
    tag=sys.argv[1]
    run(tag,sys.argv[2].split(','),int(sys.argv[3]),two(sys.argv[4:6]),'trace'in sys.argv[6:])
