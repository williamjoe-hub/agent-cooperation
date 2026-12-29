"""Observable patterns in separated kitchens. Statistical model fitted only on the training kitchens."""
from functools import lru_cache
import numpy as np
from option25 import paths
from arrival25 import Arrival,bank,predict
TIMES=(10,14,20,27,36,48,64,82,108,133,160,199,243,286)
class Tell(Arrival):
    def __init__(self):
        super().__init__()
        self.arrivals=[0]*20
        self.trials=[0]*6
        self.avail=[0]*2
        self.history=[]
    def update(self,k,z,i,t,w):
        self.watch(k,z,i,t,w.last)
        old=w.before
        if not old:return
        j=1-i;s=old[j];v=z[j];h=old[2+j];g=z[2+j]
        food=dict(old[5])
        goals=[c for c,a in old[5]if c in k.bridge]
        held=h!=g
        cs=s//4+(-k.w,k.w,1,-1)[s%4]
        near=cs in k.bridge
        pick=near and cs in food
        drop=near and not pick
        active=held or s//4!=v//4
        sending=s//4%k.w<k.w//2
        a=paths(k,s);b=paths(k,v)
        if sending:
            valid=(k.onions+k.plates)if h==1 else [c for c in k.bridge if c not in food]
        elif h==3:valid=[c for c,l in zip(k.pots,old[4])if l>20]
        elif h==5:valid=[c for c,l in zip(k.pots,old[4])if l<=20]
        elif h==9:valid=k.goals
        else:valid=goals
        oldprice=min((a[c].d for c in valid if c in a),default=42)
        newprice=min((b[c].d for c in valid if c in b),default=42)
        better=oldprice>newprice
        tried=held or better
        item=h!=1 or bool(goals)
        jam=s==v and not held
        back=len(self.history)>=2 and self.history[-2]==v//4 and s//4!=v//4
        self.history.append(s//4)
        f=[near,pick,drop,near and held,near and pick and h==1 and not held,cs in valid and not held,
           oldprice<42,better,tried,active and not tried,not active and oldprice<42,not valid and jam,
           sending and near and g!=1 and held,not sending and near and h!=1 and held,
           item and jam,back,t>6 and not active and s%4!=v%4,newprice>oldprice,held and cs not in valid,active]
        for j,event in enumerate(f):self.arrivals[j]+=int(event)
        for j,event in enumerate((valid,cs in valid,item,not valid,held,near)):self.trials[j]+=int(bool(event))
    def vector(self,k,z,i,t,w):
        a=self.features(k,z,i,t,-1)
        b=self.arrivals;n=self.trials
        a.extend(x/t for x in b);a.extend(x>0 for x in b)
        a.extend((min(w.bad)/t, max(w.ll)/(t*3.), min(1.,t/70.),w.silent/t, w.dry/t, w.moved/t))
        a.extend((b[5]/(1+n[1]),b[7]/(1+n[0]),b[8]/(1+n[0]),b[10]/(1+n[0]),b[11]/(1+n[3]),b[14]/(1+n[2]),b[18]/(1+n[4])))
        return np.asarray(a,'f')
    def infer(self,k,z,i,t,w,path):
        return predict(self.vector(k,z,i,t,w),bank(path))

