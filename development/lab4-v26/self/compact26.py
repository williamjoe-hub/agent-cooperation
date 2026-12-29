"""Build sparse arm sets from one potential exchange per role."""
from functools import lru_cache
from stock25 import choices
from exchange26 import exchanges
from wave26 import collection

@lru_cache(32)
def build(k):
    ex=exchanges(k)
    pairs={name:s for s,name in ex.items()}
    return pairs
def fresh(k):
    from exchange26 import proposals
    groups=proposals(k)
    base=collection(k)
    geo=choices(k)
    choices_by={h:[c for v,c,j,*other in geo if j==h]for h in (1,2,3)}
    choices_by_solo={}
    for name in ('pair','buffer','turn','swap'):
        s=groups[name+'_ops']
        choices_by_solo[name]={h:next(c for c,m in s if m & (1<<h))for h in (1,2,3)}
    pset={}
    def add(label,data):
        mask={}
        for c,h in data:mask[c]=mask.get(c,0)|(1<<h)
        pset.setdefault(tuple(sorted(mask.items())),label)
    def join(label,o,p,s):
        if not all(choices_by[h] for h in (1,2,3)):return
        data=[]
        for h,a in ((1,o),(2,p),(3,s)):
            for n in a:
                if n.isdigit():
                    if len(choices_by[h])>int(n):data.append((choices_by[h][int(n)],h))
                elif n in ('x','y'):
                    n2=int(n=='y');cands=[c for c,m in base['reach'+'.ops'[h]] if m & (1<<h)]
                    if n2<len(cands):data.append((cands[n2],h))
                else:data.append((choices_by_solo[{'a':'pair','b':'buffer','c':'turn','d':'swap'}[n]][h],h))
        add(label,data)
    for args in [('a','','0'),('a','','1'),('b','','b'),('0','','b'),('a','','b'),('0','','a'),('0','','c'),('0','a',''),('0','0','b'),('0','a','b'),('0','b','0'),('0','1',''),('1','','0'),('0','','1'),('01','','0'),('01','','1'),('01','','c'),('01','','b'),('b','','b0'),('b','','a'),('b','','c'),('0b','','b'),('0b','','a'),('a','','0a'),('a','','0c'),('a','','01')]:
        join('_'.join(args),*args)
    for name in ('pair_ops','buffer_ops','turn_ops','swap_ops','pair_oss','turn_oos'):
        pset.setdefault(groups[name],name)
    for name in ('reacho','reachs','reachp','opp','oos','oss','ooss'):
        pset.setdefault(base[name],name)
    return pset

