from exhaust29 import *
def test(m):
    k=kitchen(initial(public()[m],1));lib=original(k,m)
    source=[(a,b) for a,b in itertools.permutations(sorted(k.moves),2)if a//4!=b//4]
    cache={}
    for u,v in source:
        if not any(max(distance(k,a)[u],distance(k,b)[v])+d[-1]<=400 for (a,b),d,moves in lib):continue
        path=connect(k,(u,v,1,1,(23,23),()),lib)
        if path and len(path)<=400:cache[u,v]=True
    print('prior',m,len(cache),len(source),flush=True)
    wins={}
    for file in sorted(OUT.glob(f'full{m}_*.json')):
        r=read(file)
        if not r['success']or r['total']!=len(source):continue
        info={}
        idx=move_book(k,shelves(r['geo']))[3]
        for u,v in source:info.setdefault((idx[u],idx[v]),[]).append((u,v))
        rows=file.with_suffix('.out').read_text(encoding='ascii').splitlines()
        assert len(rows)==len(info)
        ns=0
        for j,(row,starts)in enumerate(zip(rows,info.values())):
            i,n,t,d,_,*a=row.split()
            if int(d)>400:continue
            for u,v in starts:
                if (u,v) not in cache:
                    ns+=1
                    if (u,v) not in wins:wins[u,v]=(file.stem,j,d)
        if ns:print(file.stem,ns,len(wins),flush=True)
    print('total',len(wins))
    if wins:save(OUT/f'extra{m}.json',[(u,v,*w)for (u,v),w in wins.items()])
if __name__=='__main__':test(int(sys.argv[1]))
