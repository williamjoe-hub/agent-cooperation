"""Fit stochastic high-throughput responses from modal path seeds and rule rollouts."""
from trainrole24 import makeboard,key_array,G,bank
from lab24 import *
from core import kitchen
from dynamics import step,initial
from respond24 import key24
from collections import Counter
from frontier24 import guard
import subprocess,argparse
def anchor(m,g,datasets):
    w=Counter()
    filemap={}
    for group,name in enumerate(['balanced','delivery','patient']):
        for folder in ('base','style'):
            p=D/'records'/folder/f'{m}_{name}.npz'
            if not p.exists():continue
            filemap[p.relative_to(D).as_posix()]=sha(p)
            with np.load(p)as f:z=f['z']
            x=z.reshape(-1,z.shape[-1]);x=x[x[:,7]<=3]
            # Convert the demonstration format to a code with a separate soup token.
            keys,n=np.unique(key_array(x),return_counts=True)
            for idx,cnt in zip(keys,n):
                key=int(idx);items=key>>34
                key=key&((1<<34)-1)
                for j in range(3):
                    b=(items>>(j*8))&255;b=b if b<128 else b-46
                    key|=b<<(34+j*8)
                w[key]+=int(cnt)*(5 if group==g else 2)
    k=kitchen(initial(public()[m],10))
    for src in datasets:
        for group in range(3):
            p=D/'openings'/src/f'{m}_{group}.json'
            if not p.exists():continue
            filemap[p.relative_to(D).as_posix()]=sha(p)
            data=read(p)
            assert data['errors']==0
            mean=np.mean([row['orders']for row in data['rows']])
            for row in data['rows']:
                z=row['start'];z=(*z[:4],tuple(z[4]),tuple(tuple(x)for x in z[5]))
                i=row['role'];weight=(36 if row['orders']>mean+.38 else 8)*(2 if group==g else 1)
                for a,b in zip(map(int,row['ours']),map(int,row['theirs'])):
                    key=key24(k,z,i,10)
                    if key is not None:w[key]+=weight
                    z,d=step(k,z,*((b,a) if i else (a,b)))
    for path in sorted((D/'chore'/str(m)).glob('*.txt')):
        if path.stat().st_size==0:continue
        style,role,width,ns,flags,noise,look,seed=map(int,path.stem.split('_'))
        if g<3 and style!=g or g==8 and style==1:continue
        filemap[path.relative_to(D).as_posix()]=sha(path)
        entries=path.read_text().splitlines()
        for line in entries[-4:]:
            num,h,*data=line.split()
            bonus=120 if int(num)>=len(entries)-1 else 12
            if width==20000 and m==7:bonus*=10
            for pair in data:
                key=int(pair.split(',')[0]);w[key]+=bonus
    return np.asarray([(key,f,i)for i,(key,f)in enumerate(w.most_common())],dtype='u8,u4,u4'),filemap

def solve(m,g,c):
    dest=G/(c.tag+f'_{m}_{g}')
    file=dest.with_suffix('.json')
    if file.exists():
        a=read(file);assert a['sha']==sha(dest.with_suffix('.bin'))
        return
    guard(2380)
    sx=time.perf_counter()
    demo,source=anchor(m,g,c.datasets)
    demo[:c.cap//4].tofile(dest.with_suffix('.src'))
    desc='1\n'+makeboard(public()[m])+'\n'+bank(g)+'\n'
    rate={0:12.65,1:15.6,4:13.6,5:11.,6:13.9,7:12.4,9:10.8}[m]
    args=[D/'weir24.exe',dest.relative_to(R),g,c.cap,c.shelves,rate,c.gamma,c.penalty,c.mode,c.extra,c.phases,c.horizon,c.risk]
    with dest.with_suffix('.log').open('wb')as f:
        proc=subprocess.run(list(map(str,args)),input=desc.encode(),stdout=f,stderr=subprocess.PIPE,cwd=R)
    if proc.returncode:raise ValueError((dest,proc.returncode,proc.stderr[-500:]))
    log=dest.with_suffix('.log').read_text().splitlines()
    sec=time.perf_counter()-sx
    info=dict(m=m,group=g,coding=10,teachers={},config=vars(c),training_input=source,base=ANCHOR,command=list(map(str,args[2:])),source=sha(D/'weir24.cpp'),script=sha(__file__),features=sha(D/'lib/counter24.h'),end=sha(D/'deadline24.h'),seed_sha=sha(dest.with_suffix('.src')),log=log,seconds=sec,sha=sha(dest.with_suffix('.bin')))
    save(file,info)
    print(dest.stem,'seconds',round(sec,2),log[-4],log[-2],log[-1],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag');ap.add_argument('maps',nargs='+',type=int)
    ap.add_argument('--groups',nargs='+',type=int,default=[8,1]);ap.add_argument('--datasets',nargs='+',default=['rush'])
    ap.add_argument('--phases',type=int,default=4);ap.add_argument('--cap',type=int,default=960000)
    ap.add_argument('--shelves',type=int,default=3);ap.add_argument('--gamma',type=float,default=.996)
    ap.add_argument('--penalty',type=float,default=.36);ap.add_argument('--extra',type=float,default=.002)
    ap.add_argument('--mode',type=int,default=3);ap.add_argument('--risk',type=float,default=.018)
    ap.add_argument('--horizon',type=int,default=63)
    v=ap.parse_args()
    for m in v.maps:
        for g in v.groups:solve(m,g,v)

