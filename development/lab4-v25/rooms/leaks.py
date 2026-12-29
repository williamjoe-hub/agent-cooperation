"""Disaggregate travel overhead using an optimistic solo completion potential."""
from drive import *
from brigade24 import finish,face,BITS
from tureen24 import duration as plan
from collections import defaultdict
def tally(tag,mode,groups):
    k=kitchen(initial(MAP,7))
    full=Counter();count=Counter();by=defaultdict(Counter);stepby=Counter();states=[];ntr=0
    def potential(line,n):
        s,b,h,g,pots,it=line[:6]
        stock=sum(BITS.get(c,0)for c,y in it if y==3)
        if h==5 and min(pots)>20:h=1
        if h==3 and max(pots)<=20:h=1
        return finish(k,s,h,*pots,stock,n)
    for name in [n for g in groups for n in SETS.get(g,(g,))]:
        data,traces=source(name,tag,mode)
        for ix,tr in enumerate(traces):
            ntr+=1;hold=0;still=0
            for t,(row,nxt)in enumerate(zip(tr,tr[1:])):
                s,b,h,g,pots,it,u,v,d,meta,goal=row
                p=s//4;q=b//4
                reference=potential(row,2)
                pred=potential(nxt,2-d)
                dt=pred-reference+1
                if pred>=900 or reference>=900:continue
                done=nxt[2]!=h
                partner=nxt[3]!=g
                hold=0 if done else hold+1;still=0 if q!=nxt[1]//4 else still+1
                jam=hold>=20;near=abs(q-p)in(1,9)
                if partner:label=('other',g,face(b))
                elif done:label=('job',h,face(s))
                elif k.moves[s][u]//4!=nxt[0]//4:label=('collide',h,q)
                elif u==4:label=('wait',h,q if jam else -1)
                elif u==5:label=('failed',h,face(s))
                elif jam:label=('stall',h,q)
                elif g==5:label=('platepeer',h,goal)
                elif isinstance(goal,int):label=('move',h,goal)
                else:label=('before',h,-1)
                full[label]+=dt;count[label]+=1;by[name][label[0]]+=dt
                stepby[label[0]]+=1
                if dt>10 and not partner:states.append((dt,name,ix,t,label))
    print('total episodes',ntr)
    total=Counter()
    for k0,v in full.items():total[k0[0]]+=v
    print('type',[(k,round(v/ntr,2),round(stepby[k]/ntr,2))for k,v in total.most_common()])
    print('losses',[(k,round(v/ntr,2),round(count[k]/ntr,2))for k,v in full.most_common(22)])
    print('gains',[(k,round(v/ntr,2))for k,v in full.most_common()[:-15:-1]])
    for name,row in by.items():print(name,' '.join(f'{k} {v/16:.1f}'for k,v in row.most_common(5)),round(sum(row.values())/16,1))
    print(sorted(states,reverse=True)[:4])
if __name__=='__main__':tally(sys.argv[1],sys.argv[2],sys.argv[3:])

