from merge30 import *
from search30 import orient,free
import sys
geom='43ps,44s,45op,20o'
M=7
k,board=spec(M)
H={1:0,3:1,5:2,9:3}
code=ast.parse((TOP/'lab4-v26/self/geometry25.py').read_text(encoding='utf8'))
code.body=[a for a in code.body if isinstance(a,ast.FunctionDef)and a.name=='descriptor']
exec(compile(code,'geometry25.py','exec'))
def starts():
    name=HERE/'prefix_starts.npz'
    if name.exists():
        with np.load(name,allow_pickle=False)as data:
            return {tuple(row):bytes(cmd)for row,cmd in zip(data['starts'].tolist(),data['commands'])}
    direct=next(HERE.glob('m7_43ps-44s-45op-20o_2_9*4122261*.json'))
    allnew={p for poses,cmd,d in readrows(direct)for p in poses}-covered(7)
    active=selected(k,board);tic=time.perf_counter()
    cmd=np.full((len(allnew),400),28,'u1');poses=np.empty((len(allnew),2),'i2')
    for i,(u,v)in enumerate(sorted(allnew)):
        z=(u,v,1,1,(23,23),());old=active(z);a=replay(k,z,old)
        assert len(a)==14
        poses[i]=(u,v);row=[6*a+b for a,b in old[:400]]
        cmd[i,:len(row)]=row
    np.savez_compressed(name,starts=poses,commands=cmd)
    print('starts',len(allnew),'seconds',round(time.perf_counter()-tic,2))
    return starts()
def query(geometry,tag,depth=20):
    base=starts(); positions=list(base);layout=shelves(geometry);info=move_book(k,layout)
    rows={};states={}
    for pos,cmd in base.items():
        z=(*pos,1,1,(23,23),());arr=[]
        for t in range(depth+1):
            desc=descriptor(z,info,k)
            if desc is not None:
                key=desc+(400,15)
                j=rows.setdefault(key,len(rows));arr.append((j,t))
            z,r=step(k,z,*divmod(cmd[t],6));assert not r
        states[pos]=arr
    source=HERE/(tag+'.in')
    write_problem(source,k,layout,list(rows),food=3,dishes=3,early=23,lag=3,limit=4,orientation=orient(7,3))
    env={**os.environ,'BANK_RAW':'1','BANK_CORE':'4','BANK_FREE':'1','BANK_FOOD':'2','BANK_DISH':'3','BANK_MEAL':'3','BANK_HELD':'6','BANK_PATH':'1'}
    free();out=source.with_suffix('.out')
    print('compressed',len(rows),'at depth',depth,flush=True)
    with source.with_suffix('.log').open('wb')as log:
        subprocess.run([str(HERE/'bank30.exe'),source.name,out.name,'8400000','15','0','10'],env=env,cwd=HERE,check=True,stderr=log,stdout=log,stdin=subprocess.DEVNULL,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW)
    lines=out.read_text(encoding='ascii').splitlines();assert len(lines)==len(rows)
    tails=[]
    for j,line in enumerate(lines):
        a,_,_,due,_,*cmd=line.split();assert int(a)==j
        tails.append(bytes(ord(c)-48 for c in cmd[0]) if int(due)<=400 else None)
    widths=collections.Counter();paths={};fallback=0
    for pos,arr in states.items():
        cmd=base[pos]
        chosen=None
        for j,t in arr[::-1]:
            tail=tails[j]
            if not tail or len(tail)+t>400:continue
            chosen=cmd[:t]+tail;break
        if chosen is None:fallback+=1;continue
        n=next((i for i,(a,b)in enumerate(zip(chosen,cmd))if a!=b),len(chosen))
        widths[n]+=1
        z=(*pos,1,1,(23,23),());q=replay(k,z,[divmod(c,6)for c in chosen])
        assert len(q)==15 and q[-1]==len(chosen),(pos,j,t,len(q),q[-1],len(chosen))
        paths[pos]=chosen
    print('prefix',sorted(widths.items()),'fallback',fallback,'unique',len(set(paths.values())),flush=True)
    samples=np.full((len(paths),400),28,'u1')
    for i,p in enumerate(paths.values()):samples[i,:len(p)]=np.frombuffer(p,'u1')
    np.savez_compressed(HERE/(tag+'.npz'),starts=np.asarray(list(paths),'i2'),commands=samples)
if __name__=='__main__':
    if len(sys.argv)<2:query(geom,'prefix30')
    elif sys.argv[1]=='starts':starts()
    else:query(sys.argv[1],sys.argv[2],int(sys.argv[3]))
