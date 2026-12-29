from exchange26 import exchanges
from lean26 import *
def run(lo,hi,dest,idx,limit,subset,mode):
    dst=WORK/(dest+'.json')
    data=json.loads(dst.read_text())if dst.exists()else {}
    for j in subset or range(lo,hi):
        if j%5==4:continue
        power()
        k,row,spec,a=family(j)
        candidates=exchanges(k)
        known=set(lines(k))|set(s for s,n in propose(k))
        preferred=['ops','oos','oss','opp','link','work','supply','ret','run','pots','tray','os']
        rank={h:i for i,h in enumerate(preferred)}
        entries=sorted(((n,q)for q,n in candidates.items()if q not in known),key=lambda v:(rank[v[0].split('_')[-1]],v[0]))
        compact=[]
        if idx==1:
            entries=[v for v in entries if v[0].startswith(('pair_','swap_'))]+[v for v in entries if not v[0].startswith(('pair_','swap_'))]
        elif idx==2:
            entries=[v for v in entries if v[0].startswith(('turn_','buffer_'))]+[v for v in entries if not v[0].startswith(('turn_','buffer_'))]
        for n,q in entries[:limit]:
            key=f'{j}_{n}'
            if key in data:continue
            r=query(j,n,q,k,row,a,MODES[mode],820000,(0,9,20,30,36,44,52,60,72),False)
            data[key]=r
            dst.write_text(json.dumps(data))
        print('done',j,len(entries),flush=True)
if __name__=='__main__':
    lo,hi,dest,idx,lim,mode,*subset=sys.argv[1:]
    run(int(lo),int(hi),dest,int(idx),int(lim),list(map(int,subset)),mode)

