"""Counterfactual evaluation of the short receiving policy from legal observations."""
from replay24 import *
from functools import lru_cache
class Circuit:
    def __init__(self,tag):
        with open(D/(tag+'.codes'),'rb') as f:
            x,y=np.fromfile(f,'i4',count=2)
            self.x,self.y=np.fromfile(f,'i4',count=2*512*10).reshape(2,512,10)
            self.ny=y
            keys=np.fromfile(f,'i4')
        self.inv=np.full(x*y*27*576,-1,'i4')
        self.inv[keys]=np.arange(len(keys),dtype='i4')
        self.table=np.memmap(D/(tag+'.actions'),'u1',mode='r').reshape(-1,len(keys))
        self.misses=0
    def __call__(self,z,i,t):
        a=int(self.x[z[i],z[i+2]]);b=int(self.y[z[1-i],z[3-i]])
        slots=dict(z[5])
        shelf=slots.get(7,1)//2+3*(slots.get(12,1)//2)+9*(slots.get(17,1)//2)
        idx=(((a*int(self.ny)+b)*27+shelf)*24+z[4][0])*24+z[4][1]
        row=self.inv[idx]
        if row<0:self.misses+=1;return None
        return int(self.table[min(399-t,len(self.table)-1),row])
def catch(k,z,i,t):
    s,h=z[i],z[i+2]
    raw=[p for p,v in zip(k.pots,z[4])if v>20]
    cooked=[p for p,v in zip(k.pots,z[4])if v<=20]
    plate=bool(cooked and (min(z[4])<=8 or not raw or t>=376))
    have=[c for c,h in z[5] if c in k.bridge and h==(5 if plate else 3)]
    if h==9:return k.first[23][s]
    if h==3 and raw:return k.first[min(raw,key=lambda p:k.dist[p][s]+4*z[4][k.pots.index(p)])][s]
    if h==5 and cooked:return k.first[min(cooked,key=lambda p:k.dist[p][s]+z[4][k.pots.index(p)])][s]
    if h==1 and have:return k.first[min(have,key=lambda p:k.dist[p][s])][s]
    if h!=1:
        slots=dict(z[5])
        free=[c for c in k.bridge if c not in slots]
        if free:return k.first[min(free,key=lambda p:k.dist[p][s])][s]
    return 4
def main(tag,panel,n,trace):
    mode=tag[3:];books=[Circuit(tag[:3]+str(i))for i in (0,1)]
    k=kitchen(initial(map_for("2"),0))
    def actor(z,i,t):
        u=books[i](z,i,t)
        if mode and u==4 and z[i+2]==1 and min(z[4])>20:
            if z[i]%4==3 and dict(z[5]).get(z[i]//4-1)==3:
                if mode=='Q'or sum(v==3 for c,v in z[5])>=2:return 5
        return u if u is not None else catch(k,z,i,t)
    for group in panel:
        rows=[]
        for job in jobs(group,"2",n):
            start=time.time()
            data=cached(*job,None,True)
            trial=counter(data,[None,actor],save_trace=trace)
            if trace:
                with gzip.open(D/f"trace-{tag}-{job[1]}.json.gz","wt")as f:json.dump(trial,f,default=int)
            for row in trial:row.pop("trace")
            rows.extend(trial)
            print(job[1],summarize(trial)[-1],round(time.time()-start,2),[b.misses for b in books],flush=True)
        print(group,summarize(rows),flush=True)
        save(D/f"{tag}-{group}.json",dict(archive=BASE,rows=rows))
if __name__=='__main__':main(sys.argv[1],sys.argv[2].split(','),int(sys.argv[3]),'trace'in sys.argv)
