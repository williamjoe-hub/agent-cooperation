"""Rank development maps by estimated avoidable loss, never by deployment identity."""
from bench import *
from district25 import speed
from pressure26 import pockets
from rivers25 import required
from work13 import area
from cmp import kind
def rows():
    for j in list(range(16))+list(range(40,96)):
        n=2 if j<16 else 1
        spec=map_for(j)
        k=core.kitchen(make(j,n)[0][0]);frame=family(j)
        rule=[];learn=[];mlp=[];raw=[]
        for label in (['coach','coach1','coach2','learn','learn1','adjusted']if j<16 else ['coach','learn','adjusted']):
            who=partner(j,label);p=samplefile(j,who,n,CONTROL)
            if not p.exists():continue
            scores=read(p)['scores']
            cls=kind(who)
            if cls=='rule':rule+=scores
            elif cls=='mlp':mlp+=scores
            elif cls=='raw':raw+=scores;learn+=scores
            else:learn+=scores
        avg=lambda z:sum(z)/len(z)if z else 0.
        peak=(372/speed(k))
        L=k.link
        o,b,x=k.onions[0],k.plates[0],k.goals[0]
        record=dict(j=j,family=frame,area=area(k),required=int(required(k)),peak=round(peak,2),rule=avg(rule),learn=avg(learn),mlp=avg(mlp),raw=avg(raw),
                    gap=round(peak-avg(rule),2),delta=round(avg(rule)-avg(learn),2),pockets=len(pockets(k)),links=[(L[o,p],L[b,p],L[p,x])for p in k.pots])
        yield record
if __name__=='__main__':
    out=list(rows())
    Path('gaps.json').write_text(json.dumps(out,indent=1),encoding='utf8')
    for r in sorted(out,key=lambda x:-x[sys.argv[1]])[:int(sys.argv[2])]:
        print(*(r[k]for k in r))
    print('pockets',[x['j']for x in out if x['pockets']])

