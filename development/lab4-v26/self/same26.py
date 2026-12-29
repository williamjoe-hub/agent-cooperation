from record26 import *
from thin26 import family
import anchor26,cruise26
print(anchor26.__file__)
n=0
for j in [*range(100),*range(200,400)]:
    if j%5==4:continue
    if j<100:
        k,*_=family(j)
    else:
        f,m,seeds=scene(j)
        k=kitchen(initial(generate(f,m),seeds[0]))
    a,b=anchor26.programs(k),cruise26.programs(k)
    if a!=b:print(j,a,b);raise AssertionError()
    n+=1
print('identical',n)

