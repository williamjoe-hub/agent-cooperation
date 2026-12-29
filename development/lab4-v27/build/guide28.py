from lab27 import *
import survey27
from bench27 import path,game,geometry,names
from dynamics import initial
from core import kitchen
from paths27 import costs,skew
from aisle_guard26 import critical
from district25 import speed
from work13 import area

FAM={0:[64,71,74,77,80,87,90,93],1:[65,68,75,78,81,84,91,94],2:[66,69,72,79,82,85,88,95],3:[67,70,73,76,83,86,89,92]}
def sets(fam):
    for study,ms in [('landdev',FAM[fam]),('survey',list(range((fam+3)%4,48,4))),('fielddev',list(range(709,829,5))if fam==3 else [])]:
        for m in ms:yield study,m
def geometry_features(s):
    k=kitchen(initial(s,73))
    r=costs(k)[3]
    return [area(k),int(critical(k)),int(skew(k)),len(k.floor),round(speed(k),1),min(z[0]for z in r),min(z[1]for z in r),min(z[3]for z in r),max(z[3]for z in r),len(k.counters)]
def evaluate(fam,tag,ref='base',g='ppo',prt=True):
    rows=[];na=0
    for st,m in sets(fam):
        actors=names(st,m)[g]
        if not all(path(tag,m,n,st).exists() and path(ref,m,n,st).exists()for n in actors):continue
        _,s=geometry(st,m)
        stats=geometry_features(s)
        def res(key):return np.ravel([game(key,m,n,st)for n in actors])
        y=res(ref);x=res(tag);d=x-y
        v=round(float(d.mean()),3)
        if prt:print(st[0],m,*stats,'avg',round(float(y.mean()),2),v,'zeros',int(sum(x==0)-sum(y==0)))
        rows.append((v,stats,int(sum(x==0)-sum(y==0)),st,m,x,y))
    return rows
def compare(fam,tag,ref='base',gs=('ppo','bc','rule'),prt=False):
    for g in gs:
        data=evaluate(fam,tag,ref,g,prt)
        if not data:continue
        x=np.concatenate([v[-2]for v in data]);y=np.concatenate([v[-1]for v in data])
        print(g,len(data),len(y),round(float((x-y).mean()),4),sum(x>y),sum(x<y),sum(v[0]>0 for v in data),sum(v[0]<0 for v in data),int(sum(x==0)-sum(y==0)))
if __name__=='__main__':
    compare(int(sys.argv[1]),sys.argv[2],sys.argv[3]if len(sys.argv)>3 else 'base')
