"""Replay transitions of a local Frontier development game."""
from frontier24 import *
from collections import Counter
def load(j,key,fam='warm',seed=1724003,n=4):
    file=W/'runs'/key/f'{j}_{fam}_{n}_{seed}.json'
    d=read(file)
    return d
def frames(r,i,x):
    spec=r['board'];seed=r['seeds'][x]
    o=initial(spec,seed)
    if x%2:o['players'].reverse()
    k=kitchen(o)
    z=encode(k,o)
    for t,s in enumerate(r['acts'][i]):
        u,v=divmod(ord(s[x])-65,6)
        y,sold=step(k,z,*((v,u)if i else (u,v)))
        yield t,z,y,u,v,sold
        z=y
def show(j,key,fam='warm',i=0,x=0,n=4,debug=0):
    d=load(j,key,fam,n=n)
    spec=d['board']
    k=kitchen(initial(spec,101))
    print(' | '.join(spec['grid']))
    print(d['orders'],d['events'][i][x])
    def pos(z,i):
        return str(z[i]//4%k.w)+str(z[i]//4//k.w)+'^v><'[z[i]%4]+'-obs'[min(z[i+2]//2,3)]
    total=0;last=None
    for t,z,y,u,v,a in frames(d,i,x):
        total+=a
        if debug or t%24==0 or y[2:4]!=z[2:4]:
            print(t,pos(z,i),pos(z,i^1),z[4],z[5],u,v,total)
if __name__=='__main__':
    args=sys.argv[1:]
    show(int(args[0]),args[1],args[2],*map(int,args[3:]))

