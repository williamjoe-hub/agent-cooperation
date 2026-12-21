"""Construct sparse cooperative prediction graphs from scratch using V7-S geometry."""
from lab8 import *
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dynamics import initial,encode
from core import kitchen,choose

def compile_model():
    reaction=(V/'src/reaction.cpp').read_text(encoding='utf-8-sig')
    s=reaction[:reaction.index('#ifndef REACTION_LIB')]
    start=s.index('vector<int> plan(State start')
    s=s[:start]+'int jointPrediction(const State&z);\n'+s[start:].replace('intent(par.z)','jointPrediction(par.z)')
    dyna=(V/'src/dyna.cpp').read_text(encoding='utf-8-sig')
    s+=dyna[dyna.index('State unpack'):dyna.index('#ifndef DYNA_LIB')]
    (D/'response8.h').write_text(s)
    subprocess.run(['g++','-std=c++17','-O3',str(D/'partner_value.cpp'),'-I',str(V/'src'),'-o',str(D/'learn8.exe')],check=True)

def task(job):
    idx,profile,n,w,h,it=job
    m=public()[idx]
    k=kitchen(initial(m,1))
    if profile==-1:profile=choose(k.vector,dict(np.load(R/'base/model.npz')))
    prefix=f'{idx}-{profile}'
    data=[str(k.w),str(len(m['grid'])),*[''.join(t).replace(' ','.') for t in m['grid']]]
    data += [str(k.first[c].get(s,4)) for c in sorted(k.first) for s in sorted(k.moves)]
    data += [str(t) for t in [profile,n,w,h,it]]
    seed=318672+731*idx
    for j in range(n):
        ob=initial(m,seed+j)
        if j%4>=2:ob['players'].reverse()
        v=encode(k,ob);role=j%2
        data.extend(map(str,[v[role],v[1-role],role,seed+10000+j]))
    start=time.perf_counter()
    output=D/f'{prefix}.bin'
    proc=subprocess.run([str(D/'learn8.exe'),str(output)],input=' '.join(data)+'\n',capture_output=True,text=True,check=True)
    a,b=proc.stdout.splitlines()
    sizes=list(map(int,a.split()));orders=list(map(int,b.split()))
    assert len(orders)==n
    rows=np.fromfile(output,dtype=[('key','<u8'),('q','<f4'),('a','u1'),('padding','u1',3)])
    assert len(rows)==sizes[2] and len(rows)>0
    rows.sort(order='key')
    file=D/(prefix+'.npz')
    np.savez_compressed(file,key=rows['key'],q=rows['q'],a=rows['a'],board=initial(m,1)['objects'])
    log=dict(idx=idx,profile=profile,params=job,seed=seed,sizes=sizes,orders=orders,seconds=time.perf_counter()-start,digest=sha(file))
    save(D/(prefix+'.json'),log)
    print(prefix,sizes,round(np.mean(orders),2),round(log['seconds'],1),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--map',type=int,nargs='+',default=[9,7,6,4,1,5])
    p.add_argument('--profile',type=int,default=-1)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--n',type=int,default=115)
    p.add_argument('--width',type=int,default=40)
    p.add_argument('--depth',type=int,default=77)
    p.add_argument('--iterations',type=int,default=370)
    p.add_argument('--reuse',action='store_true')
    args=p.parse_args()
    if not args.reuse:compile_model()
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(task,[(i,args.profile,args.n,args.width,args.depth,args.iterations) for i in args.map]))
