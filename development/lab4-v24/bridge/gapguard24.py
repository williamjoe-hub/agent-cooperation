from audit_ferry24 import *
from check_guard24 import episode
import ferry_late24
class Gap:
    def __init__(self):
        self.lock=0;self.ready=False
        self.end=ferry_late24.LastPlate()
    def choice(self,k,z,i,t,cfg):
        if self.ready and t>=366:
            u=self.end.action(k,z,i,t)
            if u is not None:return u
        s,q,h,v,ts,items=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
        if s in k.feed or t>=365 and not self.ready:return None
        b,o=k.plates[0],k.onions[0]
        if h==3 and min(ts)<=8 and max(ts)==21 and v!=5 and not any(a==5 and c in k.bridge for c,a in items):
            p=k.pots[ts.index(21)]
            if k.first[p][s]==5:
                if not self.lock and (k.link[b,o]<6 or k.dist[b][q]<cfg[0]or k.dist[o][q]+3>k.dist[b][q]):return None
                self.ready=True
                self.lock+=1
                if self.lock<=cfg[1]:return 4
        else:self.lock=0
        return None
if __name__=='__main__':
    a=newagent()
    for param in sys.argv[1:]:
        d,t=map(int,param.split(','))
        for g in ('cold','checknew','unseen2','dev','val','rules'):
            for job in jobs(g,'h',4):
                data=cached(*job,a,True)
                if not any(row[0]==job[0]for row in read(D/'gap-h.json')['rows']):continue
                for idx,r in enumerate(data['runs']):
                    if r['left']:continue
                    row,log=episode(data,r,idx,a,(d,t),Gap)
                    if log:
                        print(d,t,job[0],job[1],idx,row['old'],row['new'],row['applied'],row['start'],flush=True)

