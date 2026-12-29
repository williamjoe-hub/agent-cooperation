from lab10 import *
from submission import Agent,Episode
from dynamics import initial,encode,step,decode
from core import kitchen
def examine(m,row,display=True):
    i=row['role']
    ptr=panel(row['partner'])
    ag=Agent(R/'src')
    ag.reset(row['seeds'+str(i)],i)
    ptr.reset(row['seeds'+str(1-i)],1-i)
    from arena.engine import Engine
    obs=Engine(m).reset(row)
    k=kitchen(obs[0]);z=[encode(k,x)for x in obs]
    if display:print(k.onions,k.plates,k.pots,k.bridge,k.goals)
    ans=[0]*16;log=[[]for _ in ans]
    for t in range(400):
        a=ag.act_batch(obs);b=ptr.act_batch(obs)
        if i:a,b=b,a
        for j in range(16):
            old=z[j];z[j],r=step(k,z[j],a[j],b[j])
            if not row['orders'][j] and (t%40==0 or t<65 and old[2:4]!=z[j][2:4]):
                x=z[j];log[j].append([t,x[i]//4,x[1-i]//4,x[2+i],x[3-i],x[4],x[5]])
            ans[j]+=r
            obs[j]=decode(k,z[j],t+1)
    for j in range(16):
        if display and not row['orders'][j]:
            print(i,j,*log[j][-4:])
    print('old',row['orders'],'new',ans,flush=True)
    assert ans == row['orders']
    return [dict(layout=m['id'],partner=row['partner'],role=i,index=j,ending=log[j][-4:]) for j in range(16) if not ans[j]]
if __name__=='__main__':
    data=read(R/'logs/src-mix.json')
    report=[]
    for row in data['rows']:
        if not row['orders'].count(0):continue
        report.extend(examine(next(m for m in data['maps'] if m['id']==row['map']),row))
    assert len(report)==6 and all(all(t[4]==3 and min(t[5])==0 for t in q['ending'])for q in report)
    save(D/'diagnostic.json',report)


