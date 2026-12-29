"""Check the streamlined response against every original decision gate."""
from paired25 import *
import aisle25,detour25,lane25
from collections import Counter
def main():
    detour25.MODE=0
    lane25.MODE=3
    count=Counter()
    for j in list(range(1,64,2)):
        pools=(('bc','alt1','alt2','alt3','alt4')if j%4==1 else ('bc','alt1','alt2'))if j<32 else('rule','test')
        proto=detour25 if j%4==1 else lane25
        variant='detour25-0'if j%4==1 else 'lane25-3'
        for pool in pools:
            who=name_for(j,pool)
            old=load(j,who,2,'united24')
            new=load(j,who,2,variant)
            k=core.kitchen(initial(new['m'],0))
            for d in (old,new):
                for v,tr in enumerate(d['traces']):
                    a=proto.History()
                    b=aisle25.History()
                    for t,row in enumerate(tr):
                        count['frames']+=1
                        if row[9] or not t or tr[t-1][9]:continue
                        x=proto.attempt(k,row[:6],v//2,a,400-t)
                        y=aisle25.attempt(k,row[:6],v//2,b,400-t)
                        assert x==y,(j,who,v,t,x,y)
                        if x is not None:
                            count['proposals']+=1
                            if d==new:assert x==row[6]
                        a.a=b.a=row[6]
                    count['episodes']+=1
            count['groups']+=1
            for split in (('dev_'+FAMS[j%4])if j<32 else ('validation_'+FAMS[j%4]+'_'+pool),):
                count[split+'_base']+=sum(old['scores'])
                count[split+'_new']+=sum(new['scores'])
        print(j,count['groups'],count['frames'],count['proposals'],flush=True)
        if mem()[-1]>260:purge()
    out={'sha256':hashlib.sha256((D/'aisle25.py').read_bytes()).hexdigest(),'results':dict(count)}
    print(out)
    (D/'check-aisle.json').write_text(json.dumps(out,indent=2),encoding='utf8')
if __name__=='__main__':main()
