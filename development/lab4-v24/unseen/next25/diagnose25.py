"""Break down stall episodes and print visible trajectories."""
from paired25 import *
from collections import Counter
from cross import predict

def timing(k,z,n,i):
    j=1-i
    a,b=z[6],z[7]
    wrong=k.moves[z[i]][a]//4!=n[i]//4
    face=lambda u:u//4+(-k.w,k.w,1,-1)[u%4]
    def act(t):
        if z[t+2]==n[t+2]:return ''
        c=face(z[t])
        name='O' if c in k.onions else 'B' if c in k.plates else 'X' if c in k.goals else 'PQ'[k.pots.index(c)] if c in k.pots else '['+str(c)+']'
        return name+str(n[t+2])
    return wrong,act(i),act(j)

def gaps(tr):
    marks=[-1]+[t for t,x in enumerate(tr)if x[8]]+[400]
    return sorted(((y-x,x+1,y)for x,y in zip(marks,marks[1:])),reverse=True)

def count(tr,k,i):
    gap,s,e=gaps(tr)[0]
    clashes=shelf=ready=walked=static=held=other=0
    jobs=[Counter(),Counter()]
    errs=[0]*3
    for x,y in zip(tr,tr[1:]):
        bad,a,b=timing(k,x,y,i)
        clashes+=bad
        shelf+=bool(x[5])
        ready+=min(x[4])==0
        jobs[0][a]+=1;jobs[1][b]+=1
        walked+=x[i]//4!=y[i]//4
        static+=x[1-i]//4==y[1-i]//4
        for m in range(3):
            p=predict(k,x[:6],1-i,m)
            u,_=step(k,x[:6],*((p,x[6])if i else(x[6],p)))
            errs[m]+=u!=y[:6]
        if b:other+=1
    fill=lambda c:c['P1']+c['Q1']
    return [sum(x[8]for x in tr),gap,s,clashes,ready,shelf,static,other,fill(jobs[0]),fill(jobs[1]),jobs[0]['X1'],jobs[1]['X1'],round(min(errs)/399,3)]

def dump(d,v,options):
    i=v//d['n']
    tr=d['traces'][v]
    k=core.kitchen(initial(d['m'],0))
    print(d['j'],d['name'],v,d['var'],d['scores'],gaps(tr)[:3])
    print('O B X P',k.onions,k.plates,k.goals,k.pots)
    for y,line in enumerate(d['m']['grid']):
        print(' '.join((f'{y*k.w+x:02}'if a==' ' else a.center(2))for x,a in enumerate(line)))
    print('scores gap start locked ready shelf stationary events loads peer sold peer min-error')
    print(*count(tr,k,i))
    t0,t1=map(int,options.window.split(':'))if options.window else gaps(tr)[0][1:]
    if options.all:t0,t1=0,399
    pi=None
    for t in range(t0,min(t1+1,400)):
        x=tr[t]
        y=tr[t+1]if t<399 else step(k,x[:6],*((x[7],x[6])if i else(x[6],x[7])))[0]
        clash,a,b=timing(k,x,y,i)
        if options.events and not (a or b):continue
        row=(x[i]//4,x[i+2],x[1-i]//4,x[3-i],str(x[4]),str(x[5]),'^v><.x'[x[6]]+'^v><.x'[x[7]],'*'if clash else'',a,b)
        if not options.all and pi==row:continue
        print(t,*row)
        pi=row

def list_runs(o):
    for j in ranges(o.maps):
        for g in o.groups.split(','):
            name=name_for(j,g)
            records=[load(j,name,o.n,var)for var in o.variants.split(',')]
            k=core.kitchen(initial(records[0]['m'],0))
            for v in range(2*o.n):
                if o.index is not None and o.index!=v:continue
                for d in records:
                    if o.show:dump(d,v,o)
                    else:
                        result=count(d['traces'][v],k,v//o.n)
                        if result[1]>=o.min_gap:
                            print(j,name,v,d['var'],*result)
        if mem()[-1]>270:purge()
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('maps')
    parser.add_argument('groups')
    parser.add_argument('variants')
    parser.add_argument('-n',type=int,default=2)
    parser.add_argument('-i','--index',type=int)
    parser.add_argument('-s','--show',action='store_true')
    parser.add_argument('--min-gap',type=int,default=0)
    parser.add_argument('-a','--all',action='store_true')
    parser.add_argument('-e','--events',action='store_true')
    parser.add_argument('-w','--window')
    list_runs(parser.parse_args())
