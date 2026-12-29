from bench import *
from cross import predict,transfer
def summary(d,detail=0):
    m=d['m'];k=core.kitchen(initial(m,0));n=d['n']
    stats=[]
    if detail:
        print(*m['grid'],sep='\n')
        print('k',k.onions,k.plates,k.pots,k.goals,'transfer',transfer(k))
    for idx,tr in enumerate(d['traces']):
        i=int(idx>=n)
        last=tr[0]
        me=mate=collide=stuck=waste=cook=onion=wait=bad=waitloose=largest=flat=0
        fit=[0]*3;freq=[[0,0],[0,0]];jobs=['',''];own=[0,0,0];peer=[0,0,0]
        for t,x in enumerate(tr):
            z=x[:6];a=x[6];b=x[7]
            u,r=step(k,z,*((b,a)if i else(a,b)))
            for j in range(3):
                y=predict(k,z,1-i,j);uu,_=step(k,z,*((y,a)if i else(a,y)))
                fit[j]+=int(uu!=u)
            if r:me+=int(a==5 and z[2+i]==9);mate+=int(b==5 and z[3-i]==9)
            collide+=int(k.moves[z[i]][a] != u[i])
            stuck+=int(u[i]//4 == z[i]//4 and u[i+2]==z[i+2])
            wait+=int(u[1-i]//4 == z[1-i]//4 and u[3-i]==z[3-i])
            waste+=min(z[4])==0
            cook+=sum(0<v<=20 for v in z[4])
            for h in (0,1):
                if z[h+2]!=u[h+2]:
                    c=z[h]//4+(-k.w,k.w,1,-1)[z[h]%4]
                    if c in k.pots and z[h+2]==3:freq[h][k.pots.index(c)]+=1
                    if c in k.counters:waitloose+=1
                    stat=own if h==i else peer
                    if c in k.pots and z[h+2]==3:stat[0]+=1
                    if c in k.pots and z[h+2]==5:stat[1]+=1
                    if c in k.goals:stat[2]+=1
            flat=flat+1 if z[4]==u[4] else 0
            largest=max(largest,flat)
            if detail>1 and idx==detail-2:
                if z[2:]!=u[2:] or detail>2+n*2 or t==0:
                    print(t,z[i]//4,z[1-i]//4,z[i+2],z[3-i],z[4],z[5],'^v><.x'[a],'^v><.x'[b],r)
            last=x
        stats.append([*own,*peer,collide,stuck,wait,waste,waitloose,largest,*freq[i],*freq[1-i],min(fit)])
        if detail:print(idx,d['scores'][idx],stats[-1])
    agg=[round(x,1)for x in np.mean(stats,axis=0)]
    distances=[(k.link[k.onions[0],p],k.link[k.plates[0],p],k.link[p,k.goals[0]])for p in k.pots]
    print(d['j'],m['family'],d['name'],d['scores'],'elapsed',round(d['elapsed'],2),'post',round(d['cost']-d['pre'],2),'peak',round(d['peak'],2),distances,' '.join('%g'%x for x in agg))
if __name__=='__main__':
    print('j family name scores elapsed post peak dists own[load/plate/serve] peer[load/plate/serve] collide own-idle peer-idle waste loose maxflat own[0/1] peer[0/1] mismatch')
    for p in sorted(DATA.glob(sys.argv[1]),key=lambda p:int(p.name.split('-')[0])):
        summary(read(p),int(sys.argv[2]) if len(sys.argv)>2 else 0)
