"""Generate training-only bindings for mixed imitation and policy-gradient partners."""
from pathlib import Path
root=Path(__file__).resolve().parent
def source(n):return (root/n).read_text('utf8')
def put(n,v):(root/n).write_text(v,encoding='utf8')
h=source('geocore29.hpp')
assert h.count('peers[q].sample(z,t,temps[b],j,streams[i][t])')==1
h=h.replace('peers[q].sample(z,t,temps[b],j,streams[i][t])','mixed26(q,z,t,temps[b],j,streams[i][t])')
put('blended29.hpp',h)
p=source('catalog29.py')
p=p.replace("'terrain29.dll'","'blended29.dll'").replace('class Catalog:', '''from traverse27 import courses,students
class Catalog:''')
p=p.replace('self.cfg=cfg','''self.cfg=cfg
        pool=students.group(0,"school")
        self.packed=courses(pool)
        self.friends={name:sha(students.location(0,name))for name in pool}
        self.size=len(pool)
        assert self.size==18''')
p=p.replace('enable(self.dll,self.gamedata[m])','enable(self.dll,self.gamedata[m],self.size,self.packed)')
put('mixmaps29.py',p)
p=source('terrain29.py')
p=p.replace('from catalog29 import','from mixmaps29 import')
p=p.replace("BUILD/'geocore29.hpp'","BUILD/'blended29.hpp',BUILD/'mixture29.py',D26/'act/mentors26.h'")
p=p.replace("BUILD/'catalog29.py'","BUILD/'mixmaps29.py'")
p=p.replace("BUILD/'terrain29.dll'","BUILD/'blended29.dll'")
p=p.replace('env=Catalog(cfg);count=4','env=Catalog(cfg);count=4+env.size')
p=p.replace('peers=env.fact,code=provenance','peers=env.fact,students=env.friends,code=provenance')
p=p.replace("peer=g.integers(count,size=n,dtype='i')","peer=np.where(g.random(n)<cfg.nav,g.integers(env.size,size=n),env.size+g.integers(4,size=n)).astype('i')")
p=p.replace("group='doors',maps=","group='doors',nav=.48,maps=")
put('equip29.py',p)

