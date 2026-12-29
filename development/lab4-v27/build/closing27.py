"""Compute deadlines for each remaining transfer and plate, including both visible hands."""
import numpy as np
from option25 import paths
from pace27 import Flow,Studio

class Timing:
    def features(self,z,t):
        core,h=super().features(z,t)
        k=self.k;i=self.i;left=400-t
        data=[left<=u for u in (3,6,9,12,15,19,23,26,29,32,36,41,46,52,60,70,80,92,107,128)]
        earliest=nearest=200
        for j in (i,1-i):
            r=paths(k,z[j]);v=z[2+j]==9
            d=min(r[p].d for p in k.goals)
            data.extend((v and d<=left,v and d+3<=left,v and d>left,max(-10,min(10,left-d))*.1 if v else 0,v and d+1==left,v and d==left))
        def slack(cost):
            d=left-cost
            data.append(max(-20,min(20,d))*.05)
            data.extend(d>=u for u in (0,2,5,10,20))
        for n in (0,1):
            if n>=len(k.pots):
                data.extend((0.,)*42);continue
            c=k.pots[n];stage=z[4][n];need=max(0,stage-20)
            feed=[];plate=[];serve=[]
            x=paths(k,paths(k,z[i])[c].end)
            loop=min(x[p].d+paths(k,x[p].end)[c].d for p in k.onions)
            for j in (i,1-i):
                r=paths(k,z[j]);g=z[2+j]
                def via(item,stores):
                    if g==item:return r[c].d
                    d=min(r[u].d+paths(k,r[u].end)[c].d for u in stores)
                    for u,w in z[5]:
                        if item==w:d=min(d,r[u].d+paths(k,r[u].end)[c].d)
                    return d+(0 if g==1 else 6)
                feed.append(via(3,k.onions));plate.append(via(5,k.plates))
                serve.append(min(paths(k,r[c].end)[u].d for u in k.goals))
            gap=min(feed)+max(0,need-1)*max(1,loop//2) if need else 0
            ready=gap+21 if need else stage+1
            finish=max(ready,min(plate))+min(serve)
            slack(finish)
            for j in (0,1):
                slack(max(ready,plate[j])+serve[j]);slack(feed[j]+21+serve[j] if need else plate[j]+serve[j])
                data.extend((plate[j]<=ready,feed[j]<=gap,need>0 and feed[j]<feed[1-j],
                             feed[j]<left-21-serve[j],plate[j]<=plate[1-j],plate[j]<left-serve[j]))
            nearest=min(nearest,finish)
            if need:earliest=min(earliest,feed[0]+21+serve[0])
        data.extend((nearest>left,earliest>left,nearest+16<=left,nearest+26<=left,earliest+8<=left,
                     earliest+24<=left,self.hold[1]>left,self.empty>left,0.,0.,0.,0.))
        return np.concatenate((core,np.asarray(data,'f'))),h

class Final(Timing,Flow):
    pass

class Night(Timing,Studio):
    pass
