from meta30 import *
import ctypes,argparse,hashlib

def free():
    mem=(ctypes.c_uint64*8)();mem[0]=ctypes.sizeof(mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(mem):raise OSError()
    assert mem[4]//1024>4700000,"memory busy"

def orient(m,flags):
    def fn(k,s,c,h):
        pos=(c%k.w,c//k.w)
        x=s//4%k.w
        if m==4 and flags&1 and pos[1]==2:
            y=s//4//k.w
            if y==1:return h&8,h&6
            if y==3:return h&6,h&8
            return (h&6,h&8)if x<3 else(h&8,h&8)
        if m==7:
            if pos in ((4,5),(4,4)) and flags&1:
                return (h,0) if x==3 else (0,h)
            if pos==(4,3) and flags&2:
                return (h&6,0) if x==3 else (h&8,h&(6 if flags&4 else 14)) if x==4 else (0,h)
        if m==6 and pos==(2,4) and flags&1:
            if x==1:return (h,h&(4 if flags&4 else 12))
            return (h&(4 if flags&2 else 6),h)
        return h,h
    return fn

def solve(m,layout,lag=18,gap=18,dish=2,flags=0,limit=3,cap=4550000,solver='old',food=3,early=23,eps=3):
    goal={0:15,1:19,2:19,3:28,4:17,5:13,6:17,7:15,8:12,9:14}[m]
    k,a,idx=problems(m,layout,goal)
    rows=[(*ij,0,0,23,23,0,400,goal)for ij in idx]
    tag=f'm{m}_{layout.replace(",","-")}_{lag}_{gap}_{dish}_{flags}_{limit}_{solver}_{food}_{early}'
    if solver!='old':tag+='_'+''.join(os.environ.get(key,'a')for key in ['BANK_CORE','BANK_FREE','BANK_FOOD','BANK_DISH','BANK_MEAL','BANK_HELD','BANK_PATH'])
    if solver=='wind30':tag+='_'+''.join(os.environ.get(name,'-')for name in ('BANK_PREF','BANK_ALT','BANK_RAWLIMIT','BANK_ALTHAND'))
    tag+='_'+hashlib.sha1(layout.encode('ascii')).hexdigest()[:5]
    name=HERE/tag
    jsonfile=name.with_suffix('.json')
    if jsonfile.exists():
        rec=json.loads(jsonfile.read_text())
        print('cached',tag,rec['best'],rec['wins']);return rec
    write_problem(name.with_suffix('.in'),k,a,rows,food=food,dishes=dish,early=early,lag=lag,limit=limit,orientation=orient(m,flags))
    exe=TOP/'lab4-v25/self/gate25.exe' if solver=='old' else HERE/(solver+'.exe')
    start=time.perf_counter()
    free()
    with name.with_suffix('.log').open('wb')as log:
        rt=subprocess.run([str(exe),name.name+'.in',name.name+'.out',str(cap),str(goal),str(eps),str(gap)],cwd=HERE,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW)
    seconds=round(time.perf_counter()-start,2)
    if rt.returncode:
        print('cut',tag,seconds,name.with_suffix('.log').read_text().splitlines()[-2:],flush=True);return
    lines=name.with_suffix('.out').read_text(encoding='ascii').splitlines()
    assert len(lines)==len(rows),(tag,len(lines),len(rows))
    counts=collections.Counter()
    for j,(line,poses) in enumerate(zip(lines,idx.values())):
        ix,_,_,due,_,*cmd=line.split()
        d=int(due);assert j==int(ix)
        counts[d]+=len(poses)
        if d<=400 and os.environ.get('BANK_PATH','1')!='0':
            u,v=poses[0];z=(u,v,1,1,(23,)*len(k.pots),())
            score=0
            for c in cmd[0]:
                z,r=step(k,z,*divmod(ord(c)-48,6));score+=r
            assert score==goal and d==len(cmd[0]),(tag,j,d,score,goal)
    best=min(counts);wins=sum(v for d,v in counts.items()if d<=400)
    rec=dict(tag=tag,m=m,geo=layout,best=best,wins=wins,seconds=seconds,counts=dict(sorted(counts.items())),goal=goal)
    jsonfile.write_text(json.dumps(rec,indent=2))
    print(tag,seconds,best,wins,rec['counts'],flush=True)
    return rec
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('m',type=int);p.add_argument('layouts',nargs='+')
    p.add_argument('--solver',default='old')
    for k,v in dict(lag=18,gap=18,dish=2,flags=0,limit=3,cap=4550000,food=3,early=23,eps=5).items():p.add_argument('--'+k,type=int,default=v)
    args=vars(p.parse_args());m=args.pop('m');xs=args.pop('layouts')
    for layout in xs:solve(m,layout,**args)



