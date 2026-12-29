from hearth26 import *
from train26 import pad
from b26 import file
from pan26 import *
import hearth26
WARM=['live2-0','live2-128','live5-0','live5-128','live6-32','live6-128']
QUIET=['pg24_12','pg24_14','pg24_16','pg24_17','pg24_18','pg24_20']
def build():
    guide=initial(public()[9],41);board=np.asarray(guide['objects']).ravel()
    allmodels=[]
    for actor in WARM+QUIET:
        w=pad(file(9,actor),63)
        A,a,B,b,C,c=np.split(w,[63*26*96,63*26*96+96,63*26*96+96+96*96,63*26*96+192+96*96,63*26*96+192+96*96+96*6])
        A=A.reshape(-1,96)
        B=B.reshape(96,96)
        for k,v in enumerate(board):
            if v in (2,4,6,7,8):a+=A[26*k+{2:11,4:12,6:14,7:15,8:10}[v]]
        allmodels.append([A,a,B,b[None],C.reshape(96,6),c[None]])
    A,a,B,b,C,c=tuple(np.stack(x)for x in zip(*allmodels))
    A=A.transpose(1,0,2).copy()
    bank=[A,a,B,b,C,c]
    target=W/'fit'/'pan26.npz'
    np.savez_compressed(target,**dict(zip('AaBbCc',bank)))
    return read_pan(target)
def rich():
    cache=W/'fit'/'panprefix.npz'
    if cache.exists():
        d=dict(np.load(cache));return d
    bank=build()
    d=extended()
    k=kitchen(initial(public()[9],371));more=[]
    for kind,n,x in rows():
        if available()<4200:guard(4200)
        for ep,h in enumerate(x):
            i=ep>=len(x)//2
            now=[];u=4;w=Pan(bank);old=None
            for t,row in enumerate(h[:TICKS[-1]+1]):
                q=list(map(int,row));stock=tuple((c%82,3 if c<=81 else 5 if c<=163 else 9)for c in q[20:24]if c>0)
                z=(q[i],q[1-i],q[i+2],q[3-i],(q[4],q[5]),stock)
                if t:w.add(k,old,z,i,u)
                if t in TICKS:now.append(w.summary())
                old=z;u=q[6]
            more.append(now)
        if len(more)%256==0:print('trace',kind,n,len(more),flush=True)
    d['A']=np.concatenate((d['A'],np.asarray(more,'f')),2)
    np.savez_compressed(cache,**d)
    return d
if __name__=='__main__':
    guard(4200)
    d=rich()
    for name in cohorts:
        j=d['A'][d['h']==name,4,130:]
        print(name,'score',j.mean(0).round(2),flush=True)
    hearth26.extended=rich
    hearth26.fit('copper',0,1)
