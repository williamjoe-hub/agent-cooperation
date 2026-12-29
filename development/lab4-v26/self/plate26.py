from target26 import *
def query(m,geo,name,goal,variant=3,lag=4,gap=5,limit=2,cap=890000,times=(1,2,4,8,12,14,21,30,42),mode='known'):
    power()
    k,_=public(m)
    layout=shelves(geo)
    info=move_book(k,layout)
    entries,refs,real=base_positions(m,mode,goal,times,info,k)
    name=str(WORK/name)
    print(m,geo,len(entries),len(refs),mem(),flush=True)
    write_problem(name+'.in',k,layout,entries,food=3,dishes=2,early=23,lag=lag,limit=limit,orientation=aimed(m,variant))
    args=[str(OLD/'gate25.exe'),name+'.in',name+'.out',str(cap),str(goal),'0',str(gap)]
    with open(name+'.log','w') as f:
        result=subprocess.run(args,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW,stderr=f)
    log=Path(name+'.log').read_text().splitlines()
    if result.returncode:
        print('err',log[-3:])
        return
    print(log[-1],log[-2])
    w=outputs(name)
    pmin=min(v[2]for v in w); success=sum(t[2]<=400 for t in w)
    entries_doc=dict(m=m,mode=mode,goal=goal,setting=geo,ticks=times,queries=entries,refs=refs,real=real)
    if success:
        checked=[]
        for j,(v,z) in enumerate(zip(w,real)):
            if v[2]>entries[j][-2]:continue
            score=0
            for a,b in v[4]:
                z,r=step(k,z,a,b);score+=r
            assert score>=entries[j][-1], (m,v[:4],score)
        Path(name+'.json').write_text(json.dumps(entries_doc))
    hist=Counter()
    for u,indices in refs:
        best=max((t for t,j in indices if t+w[j][2]<=400),default=-1)
        hist[best]+=1
    print('wins',m,geo,pmin,success,'hist',sorted(hist.items()),flush=True)
if __name__=='__main__':
    query(7,'43ops,45p','t7a',15,cap=695000)

