"""Counter searches for public boards, accepting replay-verified improvements only."""
from verify25 import *
import subprocess,sys,itertools
def query(m,geo,name,goal,mode='skill',gap=3,cap=2900000,food=3,dish=2,early=23,lag=0,limit=3,filter=None,solver='gate25'):
    power()
    k,_=public(m)
    layout=shelves(geo)
    info=move_book(k,layout)
    if len(info[0])>64:return dict(error='pose')
    entries,refs,real=base_positions(m,mode,goal,(0,),info,k)
    if mode=='skill'and m in (5,6,7,9):
        first=[(a,b)for a,h in k.dist[k.onions[0]].items()for b,d in k.dist[k.plates[0]].items()if h==1 and d==1 and a//4!=b//4]
        first.extend((a,b)for a,h in k.dist[k.onions[0]].items()for b,d in k.dist[k.onions[0]].items()if h==1 and d<=3 and a//4!=b//4)
        for a,b in [(a,b) for x,y in first for a,b in [(x,y),(y,x)]]:
            z=(a,b,1,1,(23,23),())
            d=descriptor(z,info,k)+(400,goal)
            if d not in entries:entries.append(d);real.append(z)
    name=str(WORK/name)
    write_problem(name+'.in',k,layout,entries,food=food,dishes=dish,early=early,lag=lag,limit=limit,orientation=filter)
    args=[str((OLD if '25'in solver else WORK)/(solver+'.exe')),name+'.in',name+'.out',str(cap),str(goal),'40',str(gap)]
    with open(name+'.log','w') as f:
        result=subprocess.run(args,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW,stderr=f)
    log=Path(name+'.log').read_text().splitlines()
    meta=dict(m=m,geo=geo,name=name,mode=mode,goal=goal,gap=gap,lag=lag,limit=limit)
    if result.returncode:return {**meta,'error':log[-1]}
    count,edges=next((int(line.split()[1]),int(line.split()[3]))for line in log if line.startswith('done '))
    w=outputs(name)
    pmin=min(v[2]for v in w); success=sum(t[2]<=400 for t in w)
    entries_doc=dict(m=m,mode=mode,goal=goal,setting=geo,ticks=[0],queries=entries,refs=refs,real=real)
    if success:
        checked=[]
        for v,z in zip(w,real):
            if v[2]>400:continue
            score=0
            for a,b in v[4]:
                z,r=step(k,z,a,b);score+=r
            assert score>=goal, (m,v[:4],score)
        Path(name+'.json').write_text(json.dumps(entries_doc))
    return {**meta,'states':count,'edges':edges,'min':pmin,'wins':success,'total':len(w)}
def configs(m):
    if m==5:
        for geo in ('30o,01o,66p','30o,50s,66p','30o,01s,66p','30o,40o,50o','84o,66op,01s','50o,84o,26p','30o,50s,26p','01os,66po,84s','30op,84o,01s','30os,01os,66op'):yield geo
    if m==6:
        for geo in ('24ops','24ops,03o','24ops,23o','24ops,46s','24ops,34o','24op,34s,46s','24os,23p,46s','24os,03o,34o','24op,03p,02o','24ops,46o,03o'):yield geo
    if m==4:
        for geo in ('32o,42o,22o','32o,42o,52o','32o,42o,22op,52s','32o,42o,22p,52os','32o,42o,22op,52os','32op,42os,22o','32op,42os,52o','32op,42os,22p,52s','32ops,42ops'):yield geo
    if m==3:
        for extras in ('10o','02o','03o','02p','14o','61o','64o','63o','83o','60o','14p','02s','10p','03p','61op','64op','14op'):
            geo='21ops,24ops,'+extras
            k,_=public(m)
            if int(extras[1])*k.w+int(extras[0])not in k.counters:continue
            yield geo
    if m==7:
        base='43ops,45p'
        for extra in ('20o','01o','10o','30o','44p','44s','84s','82o','50o','60o','50s','20p','26p','84p','36p','82s','83s','81o','76p','45o','44o','53s','43o'):
            c=int(extra[1])*9+int(extra[0]);k,_=public(m)
            if c in (31,49)or c not in k.counters:continue
            yield base+','+extra
        for extra in ('01o','10o','30o','44p','44s','84s','82o','50o','60o','44o','84p','26p','83s','76p','36p'):
            c=int(extra[1])*9+int(extra[0]);k,_=public(m)
            if c in (31,49)or c not in k.counters:continue
            yield base+',20o,'+extra
def run(m,name):
    goal={3:27,4:17,5:13,6:17,7:15,9:14}[m]
    dst=WORK/(name+'.json')
    data=json.loads(dst.read_text())if dst.exists()else {}
    for i,geo in enumerate(configs(m)):
        if geo in data:continue
        boot=name+'_'+str(i)
        opts=dict(mode='known'if m<5 else 'skill',lag=0,gap=4,cap=2950000)
        try:r=query(m,geo,boot,goal,**opts)
        except AssertionError as e:print('assert',e,flush=True);continue
        if r.get('error')=='node capacity':
            opts.update(gap=2,limit=2)
            r=query(m,geo,boot,goal,**opts)
        data[geo]=r;dst.write_text(json.dumps(data))
        print(m,geo,r.get('states',0)//1000,'min',r.get('min'),r.get('wins'),r.get('total'),r.get('error',''),flush=True)
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):run(m,'pub'+str(m))

