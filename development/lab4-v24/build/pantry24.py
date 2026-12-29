"""Test achievable throughput on public boards, from station-to-station reachability."""
from lab24 import *
import argparse,subprocess
from frontier24 import guard
HERE=D/'squad'
GOALS=[15,19,19,27,17,13,17,15,12,14]
def build():
    path=HERE/'pantry.exe'
    proc=['g++','-O3','-std=c++17','-march=haswell','-static','pantry.cpp','-o',path.name]
    if not path.exists() or path.stat().st_mtime <max((HERE/n).stat().st_mtime for n in ('pantry.cpp','world2.hpp')):
        subprocess.run(proc,cwd=HERE,check=True)
    return path
def run(key,exe):
    conf=key.split('-')
    m,mode,delay,who,offset=map(int,conf[:5])
    pair=conf[5]
    tiles=list(map(int,conf[6:]))
    folder=HERE/'pantry';folder.mkdir(exist_ok=True)
    grid=public()[m]['grid']
    args=[str(exe),str(GOALS[m]),'400',str(mode),key+'.txt',str(delay),str(who),pair,str(offset)]
    assert all(''.join(grid)[v]=='W'for v in tiles),key
    data=' '.join(map(str,[m,len(grid[0]),len(grid),*(r.replace(' ','.')for r in grid),len(tiles),*tiles]))
    dest=folder/(key+'.json')
    if dest.exists():return
    guard(3750)
    t=time.perf_counter()
    with (folder/(key+'.log')).open('wb')as log:
        p=subprocess.run(args,input=data.encode(),cwd=folder,stderr=log)
    path=folder/(key+'.txt')
    last=' '.join(path.read_text().splitlines()[-1].split()[:2]) if path.exists() and path.stat().st_size>0 else '-'
    msg=(folder/(key+'.log')).read_text().splitlines()[-1][:80]
    print(key,p.returncode,last,round(time.perf_counter()-t,1),msg,flush=True)
    save(dest,dict(key=key,exe=sha(exe),last=last,code=p.returncode,profile=msg))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('keys',nargs='+');args=p.parse_args()
    exe=build()
    for key in args.keys:run(key,exe)
