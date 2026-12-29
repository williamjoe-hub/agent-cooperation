from ppo24 import *
import collections
def samples(sect,group):
    for g in group:
        if g.startswith('ppo'):
            for r in map(int,g[3:]):
                for e in (32,64,96):
                    p=f'scratch-{r}-{e}'
                    yield g,p,duel(p,None)
        else:
            for job in jobs(g,'3',6):
                if cache(*job).exists():yield g,job[1],cached(*job,None,True)
def canonical(w):return tuple(w[:4])+(tuple(w[4]),tuple(map(tuple,w[5])))
def info(d,g):
    k=kitchen(initial(d['map'],99))
    for index,r in enumerate(d['runs']):
        if not r['left']:continue
        i=r['role'];j=r['slot']
        path=d['traces'][index]
        a=Style(SIGNAL)
        feed=plate=sales=rest=empty=drop=back=hot=0
        for t,line in enumerate(path):
            z=canonical(line)
            a.update(k,z,i)
            a.sent(line[6+i])
            if t:
                v=prev[3-i];h=prev[2+i]
                now=z[3-i]
                feed+=v==3 and now==1
                plate+=v==1 and now==5
                sales+=v==9 and now==1 or h==9 and z[2+i]==1
                rest+=prev[1-i]==z[1-i]and v==now
                empty+=v==1
                drop+=prev[5]!=z[5]and v!=now
                hot+=max(z[4])<=20
                if t>=2:back+=path[t-2][1-i]//4==z[1-i]//4!=prev[1-i]//4
            prev=z
            if t in (10,15,20,25,30,35,40,50,60,75,90,110):
                yield dict(t=t,group=g,peer=d['peer'],idx=index,active=r['active'],score=r['score'],feed=feed,plate=plate,sales=sales,rest=rest,empty=empty,drop=drop,back=back,hot=hot,pg=a.prob[6],rule=sum(a.prob[:3]),prob=a.prob)
            if t>=110:break
if __name__=='__main__':
    out=[]
    for g,p,d in samples(0,sys.argv[1].split(',')):
        out.extend(info(d,g))
    save(D/'trace-ppo.json',out)
    for t in (10,25,40,60):
        for g in sys.argv[1].split(','):
            rows=[r for r in out if r['group']==g and r['t']==t]
            if rows:
                print(t,g,len(rows),*[round(float(np.mean([r[k]for r in rows])),2)for k in 'active score feed plate sales rest empty drop back hot pg rule'.split()])

