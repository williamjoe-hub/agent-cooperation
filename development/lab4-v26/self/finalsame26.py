from record26 import *
from wake26 import dataset
import selfanchor26 as target, cruise26, aurora26
from ceiling26 import last
test=last()
counts=Counter();steps=0
for j in [*range(150),*range(200,400)]:
    if j%5==4:continue
    if j<150:k,*_=dataset(j)
    else:
        f,m,seeds=scene(j)
        k=kitchen(initial(generate(f,m),seeds[0]))
    assert target.first_plan(k)==aurora26.first_plan(k)
    a,b=target.programs(k),cruise26.programs(k)
    size=sum(v==1 for c in k.onions+k.plates+k.pots+k.goals for v in k.dist[c].values())
    if a!=b:
        assert size>=9
        if j<100 and sum(test[j]['delta']):raise ValueError((j,size,a,b))
        counts[size]+=1
    steps+=1
print('checked',steps,'directed routes and post budget cuts',counts)

