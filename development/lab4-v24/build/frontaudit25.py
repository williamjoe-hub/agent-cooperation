from lab24 import *
from dynamics import encode,decode,step,initial
from core import kitchen
from collections import Counter
import argparse
def history(j,fam,entry,who,role):
    p=D/'frontier/runs'/entry/f'{j}_{fam}_4_1724003.json'
    meta=read(p)
    o=initial(meta['board'],meta['seeds'][who])
    if who%2:o['players'].reverse()
    k=kitchen(o)
    z=encode(k,o);sold=0;log=[]
    for t,s in enumerate(meta['acts'][role]):
        a,b=divmod(ord(s[who])-65,6)
        y,d=step(k,z,*((b,a)if role else(a,b)))
        log.append((z,a,b,d,y))
        sold+=d;z=y
    assert sold==meta['orders'][role][who]
    return meta['board'],log,k
def report(j,fam,entry,who,role,lo,hi):
    b,l,k=history(j,fam,entry,who,role)
    print(j,fam,entry,who,role,b['grid'])
    n='UDRL.I'
    for t in range(lo,hi):
        z,a,c,d,y=l[t]
        print(t,z[role]//4,z[role+2],n[a],z[1-role]//4,z[3-role],n[c],*z[4],z[5])
    for j in (role,1-role):
        print('chef',j,Counter((z[j]//4,z[j+2])for z,*_ in l).most_common(5))
        print('actions',Counter((z[j]//4,z[j+2],y[j+2])for z,a,c,d,y in l if z[j+2]!=y[j+2]).most_common(8))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('j',type=int);p.add_argument('tag')
    p.add_argument('--family',default='warm');p.add_argument('--lo',type=int,default=0);p.add_argument('--hi',type=int,default=0)
    p.add_argument('--role',type=int,default=0);p.add_argument('--sample',type=int,default=0)
    x=p.parse_args();report(x.j,x.family,x.tag,x.sample,x.role,x.lo,x.hi)

