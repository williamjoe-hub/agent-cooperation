from test18 import *
def runpart(job):
    m,name=job
    spec=layout(m);k=kitchen(initial(spec,1))
    a=Agent(R/'base')
    Episode.skip=False;Episode.grade=0
    rows=[]
    for i in (0,1):
        s=419268+sum(ord(t)for t in m)*143
        seeds=[s+j for j in range(8)]
        a.reset([v+i+101 for v in seeds],i)
        b=actor(name,m,[v+102-i for v in seeds],1-i)
        obs=[initial(spec,u) for u in seeds]
        for o in obs[1::2]:o['players'].reverse()
        z=[encode(k,o)for o in obs]
        journals=[tasks18.Journal() for o in obs]
        st=np.zeros((len(obs),5))
        for t in range(66):
            actions=a.act_batch(obs);others=b.act_batch(obs)
            if i:actions,others=others,actions
            for j,x in enumerate(z):
                u,v=actions[j],others[j]
                y,d=step(k,x,u,v)
                r=journals[j]
                if not a.sessions[j].active:
                    r.update(k,x,i)
                    r.sent((u,v)[i])
                    st[j,0]+=int(r.idle>=2)
                    st[j,1]+=int(r.held>=12)
                    st[j,2]+=int(r.repeat>=2)
                    st[j,3]+=int(r.clash>0)
                    st[j,4]+=int(x[1-i]==y[1-i] and x[3-i]==y[3-i])
                    if r.n in (13,23,35,55):
                        rows.append([m,name,r.n,round(r.error(),3),r.items,r.tasks,*st[j].tolist()])
                z[j]=y
                obs[j]=decode(k,y,t+1)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(8)as pool:
        rows=sum(pool.map(runpart,[(m,n) for m in ('1','4','9') for n in 'pg0 pg1 pg2 pg3 pg4 pg5 pg6 updated other dev1 dev2 dev3 oak drift steel rose coral pine peach lilac'.split()]),[])
    save(D/'behavior.json',rows)
    for idx in ('1','4','9'):
        for t in (13,23,35,55):
            for bc in (0,1):
                x=np.array([r[3:] for r in rows if r[0]==idx and r[2]==t and (r[1] in 'oak drift steel rose coral pine peach lilac'.split())==bc])
                print(idx,t,bc,np.round(x.mean(0),2))

