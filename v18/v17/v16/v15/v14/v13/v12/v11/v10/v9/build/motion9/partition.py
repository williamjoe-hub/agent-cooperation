"""Offline paired diagnostic by graph shape and by map, without changing actions."""
from stats import *
from dev import generate, kitchen, initial
from passage8 import difficult
from context_policy import threshold

def partition(tags,mode):
    ref = {}
    total = collections.defaultdict(list)
    by = collections.defaultdict(list)
    diff = collections.defaultdict(dict)
    for r in rows(tags):
        key = (r["g"],r["f"],r["name"],r["offset"],r["n"])
        if r['mode']=='base':
            ref[key]=r
            continue
        if key not in ref or mode!=r['mode']:continue
        k=kitchen(initial(generate(r['f'],r['g']),1))
        sets=['all']
        f=r['f']
        if difficult(k):sets+=['complex']
        if threshold(k)==1 and not k.ring:sets+=['long']
        for s in sets:
            for label in ['combined',f,r['name']]:
                values=[a-b for a,b in zip(r['orders'],ref[key]['orders'])]
                total[s,label]+=values
                by[s,label].append(statistics.mean(values))
                diff[s,label][key[:2]]=diff[s,label].get(key[:2],[])+values
    for (s,label),v in sorted(total.items()):
        if label not in ('combined','multiroom','bottleneck','open','ring'):continue
        per_map=[statistics.mean(q) for q in diff[s,label].values()]
        print(s,label,len(v),sum(v),round(statistics.mean(v),3),len(per_map),'maps',round(statistics.stdev(per_map)/(len(per_map)**.5),3) if len(per_map)>1 else '-')
if __name__=='__main__':partition(sys.argv[2:],sys.argv[1])
