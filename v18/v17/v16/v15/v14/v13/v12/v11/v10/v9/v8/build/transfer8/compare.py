from pathlib import Path
import sys,json,statistics
D=Path(__file__).resolve().parent
def data(f):
    return {(x['family'],x['seed']):x for x in json.loads((D/(f+'.json')).read_bytes())}
def summary(a,b,i,j):
    base=data(a); cand=data(b)
    for family in ('open','ring','bottleneck','handoff','multiroom','all'):
        keys=[k for k in base if k in cand and (family=='all' or k[0]==family)]
        if not keys:continue
        ds=[]
        sec=[]
        for k in keys:
            aa=base[k][i]['orders'];bb=cand[k][j]['orders']
            ds.extend(y-x for x,y in zip(aa,bb))
            sec.append(cand[k][j]['seconds'])
        print(family,len(ds),'d',round(sum(ds)/len(ds),4),'gain',round(sum(max(0,d) for d in ds)/len(ds),4),'w',sum(d>0 for d in ds),'l',sum(d<0 for d in ds),'maxsec',round(max(sec),3),'avgsec',round(statistics.mean(sec),3),'gainers',[(k[1],sum(cand[k][j]['orders'])-sum(base[k][i]['orders'])) for k in keys if sum(cand[k][j]['orders'])>sum(base[k][i]['orders'])][:10])
if __name__=='__main__':summary(*sys.argv[1:])
