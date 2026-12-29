"""Compare the streamlined role policy against the complete developmental gate."""
if __name__=='__main__':
    import resource25
    resource25.wait()
from paired25 import *
import calm25,pantry25,rare25
from collections import Counter
def check(a,b):
    k=core.kitchen(initial(a['m'],0))
    summary=Counter()
    calm25.MODE=4
    for d in (a,b):
        for v,tr in enumerate(d['traces']):
            a0=calm25.History()
            b0=pantry25.History()
            for t,row in enumerate(tr):
                summary['frames']+=1
                if not t or row[9]or tr[t-1][9]:continue
                x=calm25.attempt(k,row[:6],v//2,a0,400-t)
                y=pantry25.attempt(k,row[:6],v//2,b0,400-t)
                assert x==y,(d['name'],d['j'],v,t,x,y,row[:6],vars(b0),vars(a0.r))
                if y is not None:
                    summary['proposals']+=1
                    if d==b:assert y==row[6]
                a0.a=b0.a=row[6]
            summary['episodes']+=1
    summary['groups']+=1
    return summary

def main():
    totals=Counter()
    for group in ('bc','alt1','alt2'):
        n=name_for(11,group)
        totals.update(check(load(11,n,2,'lane25-3'),load(11,n,2,'calm25-4')))
    root=D/'rare'
    chosen=json.loads((root/'geometry-0_64-0_5.json').read_bytes())
    for item in chosen:
        if not item['usable']:continue
        for group in ('primitive','direct','rule'):
            n=rare25.partners(item['n'],item['u'],group)
            a,b=[read(root/f"{item['seed']}-{n}-2-{variant}.dat")for variant in ('aisle25','calm25-4')]
            totals.update(check(a,b))
    data=dict(sha256=hashlib.sha256((D/'pantry25.py').read_bytes()).hexdigest(),totals=dict(totals))
    print(data,flush=True)
    (D/'check-pantry.json').write_text(json.dumps(data,indent=2),encoding='utf8')
if __name__=='__main__':main()
