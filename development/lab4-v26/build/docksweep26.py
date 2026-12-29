"""Delayed and immediate switching compared from identical episode prefixes."""
from harvest26 import *
from tell26 import TIMES
def switches(v,ii,p):
    t=ii[...,3];bad=ii[...,5];strong=ii[...,6];dry=ii[...,7]
    score=p[...,2];bc=p[...,1];rule=p[...,0]
    source=ii[...,4]
    enough=(strong==0)&(bad>=np.maximum(4,.167*t))
    jam=(dry>=37)&(bc<.3)&(rule<.12)
    if v==1:return enough&((score>np.where(t<35,.93,.74))|jam)
    if v==2:return enough&((score>np.where(t<35,.98,.82))|jam)
    if v==3:return enough&((score>np.where(t<40,.965,.77))|jam)&((t>=20)|(dry>17))
    if v==4:return enough&((score>np.where(t<45,.982,.85))|jam)&(t>=27)
    if v==5:return enough&((score>np.where(t<40,.965,.77))|jam)&((t>=27)|(source==0))
    if v==6:return enough&((score>np.where(t<40,.965,.77))|jam)&((t>=27)|(source==1))
    if v==7:return enough&((score>np.where(t<40,.977,.85))|jam)&(t>=14)
    if v==8:return enough&((score>np.where(t<45,.97,.84))|jam)&((t>=36)|(source==0))
    if v==9:return enough&((score>np.where(t<40,.95,.75))|jam)&(t>=14)
    if v==10:return enough&((score>np.where(t<35,.90,.72))|jam)&((bad>=6)|(source==0))
    if v==11:return enough&((score>np.where(t<30,.94,.84))|jam)&(bad>=.22*t)
    if v==12:return enough&((score>np.where(t<30,.86,.69))|jam)
    raise ValueError(v)
def test():
    guard(5300)
    with np.load(D/'tell/diagnostic.npz')as a:
        i=a['ids'].reshape(-1,len(TIMES),9);p=a['p'].reshape(-1,len(TIMES),3)
    ids=i[:,0,:]
    result=[];iter=range(1,13)
    for j in range(24,32):
        r=Shore(j)
        for v in iter:
            sel=ids[:,0]==j
            plan=switches(v,i[sel],p[sel]);time=np.where(plan,i[sel,:,3],400).min(1)
            early=time[:len(r.ids)]
            x=r.test('tide26',2400,early)
            y=r.test('tide26',480,early)
            score=np.where(r.side,x[:,0],y[:,0])
            gain=score-r.base
            types=ids[sel,8]
            side=ids[sel,4]
            result.extend([[j,v,k,s,u,w,d,h] for k,s,u,w,d,h in zip(types,side,time,np.pad(score,(0,len(types)-len(score))),np.pad(gain,(0,len(types)-len(gain))),np.pad(r.base,(0,len(types)-len(r.base))))])
        print(j,flush=True)
    a=np.array(result);np.savez_compressed(D/'tell/docksweep.npz',a=a)
    for v in iter:
        b=a[a[:,1]==v];print(v,*[sum(b[b[:,2]==k,4]<400)for k in (0,1,2)],end=' ')
        for c in (1,0):
            u=b[(b[:,2]==2)&(b[:,3]==c)]
            print(round(u[:,6].mean(),2),sum(u[:,5]==0),sum((b[:,3]==c)&(b[:,2]==1)&(b[:,4]<400)),end=' ')
        print()
if __name__=='__main__':test()
