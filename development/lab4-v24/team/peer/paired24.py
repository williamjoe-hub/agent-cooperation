"""Report paired map- and terrain-aware counts without interpreting them as OJ results."""
import statistics,sys,json
from result24 import *
from random import Random
def paired(variant,split,n,write=False,ref='v22'):
    lo,hi={'fit':(0,12),'test':(12,24),'all':(0,24),'extra':(24,36),'transfer':(36,54),'practice':(54,66),'final':(66,90),'alley':(90,102),'alley-dev':(90,96),'alley-test':(96,102)}[split]
    rows=[]
    for path in sorted(D.glob(f'*-{n}-{variant}-0.dat')):
        j,name=path.stem.split('-')[:2]
        if not lo<=int(j)<hi:continue
        base=load(D/f'{j}-{name}-{n}-{ref}-0.dat')
        new=load(path)
        f=base['map']['family'];g=group(name)
        a,b=base['scores'],new['scores']
        rows.append(dict(map_index=int(j),terrain=f,peer=name,cohort=g,baseline=a,candidate=b,change=sum(b)-sum(a),
                         starts=new.get('starts',[]),base_seconds=round(base['ours'],4),
                         new_seconds=round(new['ours'],4),peak=round(new['peak'],4)))
    if not rows:raise RuntimeError('No records')
    random=Random(170199)
    def summary(rr):
        games=[(a,b)for r in rr for a,b in zip(r['baseline'],r['candidate'])]
        paired=[b-a for a,b in games]
        layout={}
        for r in rr:layout.setdefault(r['map_index'],[]).extend([b-a for a,b in zip(r['baseline'],r['candidate'])])
        delta=[sum(v)/len(v)for v in layout.values()]
        sims=sorted(sum(random.choices(delta,k=len(delta)))/len(delta)for _ in range(3000))
        return dict(games=len(games),layouts=len(layout),orders_old=sum(a for a,b in games),orders_new=sum(b for a,b in games),
                    change=sum(paired),mean_change=round(sum(paired)/len(games),5),
                    wins=sum(x>0 for x in paired),losses=sum(x<0 for x in paired),draws=paired.count(0),
                    failures=[sum(a==0 for a,b in games),sum(b==0 for a,b in games)],
                    map_bootstrap=[round(sims[75],4),round(sims[-76],4)])
    groups={'ALL':rows}
    for r in rows:
        for label in (r['terrain'],r['cohort']):
            groups.setdefault(label,[]).append(r)
    groups['learned']=[r for r in rows if r['cohort']!='Rule']
    results={k:summary(v)for k,v in groups.items()if v}
    for k,v in results.items():
        print(f"{k:12} {v['games']:4} {v['orders_old']:5} {v['orders_new']:5} {v['change']:+4} {v['mean_change']:+7.3f} {v['map_bootstrap']} 0s{v['failures']}")
    if write:(D.parent/f'summary-{variant}-{split}-{n}.json').write_text(json.dumps(dict(variant=variant,tag=split,reference=ref,results=results,rows=rows),indent=1))
    return results
if __name__=='__main__':paired(sys.argv[1],sys.argv[2],int(sys.argv[3]),'save'in sys.argv[4:],ref=sys.argv[5] if len(sys.argv)>5 else 'v22')

