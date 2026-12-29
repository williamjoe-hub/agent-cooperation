"""Independent bottleneck subset stratified by the distance from each pot to supplies."""
import survey27 as s
from lab27 import *
from core import kitchen
from dynamics import initial
from paths27 import costs,skew
from functools import lru_cache
@lru_cache(None)
def subset():
    groups=[[],[]]
    layouts=set()
    for idx in range(3562,20002,5):
        spec=s.terrain(idx)
        if spec['map_hash'] in layouts:continue
        layouts.add(spec['map_hash'])
        k=kitchen(initial(spec,11))
        asym=skew(k) and min(a[1]for a in costs(k)[-1])<8
        sel=groups[int(asym)]
        if len(sel)<10:sel.append(idx)
        if min(map(len,groups))==10:break
    assert min(map(len,groups))==10
    return [u for pair in zip(*groups)for u in pair]
def instance(r):
    v=r-1000
    return subset()[v],88+(v//2*3)%4
s.instance=instance
if __name__=='__main__':
    if sys.argv[1]=='partners':
        for r in range(1000+int(sys.argv[2]),1020,int(sys.argv[3])):s.work(*instance(r),3400)
    elif sys.argv[1]=='list':print(subset())
    else:s.bench27.run(s.bench27.args())
