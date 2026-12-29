import json,statistics,sys,collections
from pathlib import Path
D=Path(__file__).resolve().parent
def rows(tags):
    for tag in tags:
        for line in (D/(tag+'.jsonl')).read_text().splitlines():
            try:yield json.loads(line)
            except json.JSONDecodeError:continue
def score(tags):
    ref={}
    out={}
    for r in rows(tags):
        f,g,m,p=r['f'],r['g'],r['mode'],r['name']
        key=(f,g,p,r['offset'],r['n'])
        if m=='base':ref[key]=r['orders'];continue
        if key not in ref:continue
        values=[a-b for a,b in zip(r['orders'],ref[key])]
        for n in ['all',p,f,str(g),p+f]:
            A=out.setdefault((m,n), [0]*9)
            A[0]+=len(values);A[1]+=sum(values);A[2]+=sum(q>0 for q in values);A[3]+=sum(q<0 for q in values);A[4]+=ref[key].count(0);A[5]+=r['orders'].count(0);A[6]+=sum(x[-1] for x in r['stats']);A[7]+=sum(ref[key]);A[8]+=sum(r['orders'])
    return out
if __name__=='__main__':
    if sys.argv[1]=='view':
        for r in sorted(rows(sys.argv[2:]),key=lambda v:(v['f'],v['g'],v['name'])):
            d=[round(statistics.mean(v),1) for v in zip(*r['stats'])]
            print(r['f'][:2],r['g'],r['name'],r['orders'],*(d[j] for j in [1,4,5,6,7,8,9,10,11,12,13]))
    else:
        for k,v in sorted(score(sys.argv[1:]).items()):
            if k[1] in ('all','team','neural','plain','shared','direct','multiroom','bottleneck','open','ring','rush'):print(*k,*v)
