"""Explore soup and plate drops against the mode of each rule teacher."""
from lab24 import *
from trainclub24 import makeboard
import subprocess,argparse
def work(m,st,r,b,n,h,j,l,seed):
    a=D/'chore'/str(m)/('_'.join(map(str,[st,r,b,n,h,j,l,seed]))+'.txt')
    if a.is_file() and a.stat().st_size:return
    a.parent.mkdir(exist_ok=True,parents=True)
    arg=(D/'chore24.exe',a,st,r,b,n,h,j,l,seed)
    t=time.monotonic()
    out=subprocess.run(list(map(str,arg)),input='1\n'+makeboard(public()[m])+'\n',capture_output=True,text=True,check=True,timeout=240)
    print(m,st,r,b,n,h,j,l,seed,round(time.monotonic()-t,2),out.stdout.split('orders ')[-1].strip(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('maps',type=int,nargs='+')
    for k,d in [('styles',[0,1,2]),('roles',[0,1])]:p.add_argument('--'+k,type=int,nargs='+',default=d)
    for k,d in [('width',7000),('shelves',2),('flags',7),('noise',20),('look',0),('seed',0)]:p.add_argument('--'+k,type=int,default=d)
    a=p.parse_args()
    for s in a.styles:
        for r in a.roles:
            for m in a.maps:
                work(m,s,r,a.width,a.shelves,a.flags,a.noise,a.look,a.seed)
