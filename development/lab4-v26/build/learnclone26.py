"""Learn the service policy from imitative collaborators using the route forecast and a centralized critic."""
from lab25 import *
import looktrain26 as lt, class26 as school
import argparse
def students(m,g):
    basic=school.group(m,'school')
    warm=[f'live{v}-{k}'for v in range(4)for k in (0,32,64)if school.location(m,f'live{v}-{k}').exists()]
    if g=='demonstrated':return basic*2+warm
    if g=='demomix':return basic+warm+warm[::2]
    if g=='course':return basic*2+basic[::2]
    raise ValueError(g)
def train(a):
    lt.file=school.location
    lt.names=students
    lt.setup=school.class_setup
    lt.train(a)
    files=[D/'learnclone26.py',D/'student26.py',D/'class26.py',D/'act/partner26.h',D/'act/mentors26.h',D/'act'/f'{a.method}.dll']
    save(D/'act'/a.out/'cohort.json',{f.name:sha(f)for f in files})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out');p.add_argument('m',type=int);p.add_argument('method');p.add_argument('group')
    p.add_argument('--shape',type=int,nargs=4,default=[576,80,48,18])
    p.add_argument('--load');p.add_argument('--plus')
    for k,d in dict(n=24,steps=2600,save=200,seed=2853203,mb=1152,epochs=3,script=.026,low=.855,high=1.12,ent=.03,lr=.00126,lam=.962,gamma=.995,drop=.004,jam=.006,cost=.002,shape_reward=1.49,tail=.28,vf=.32,guard=4880,clone=.026).items():
        p.add_argument('--'+k,type=type(d),default=d)
    train(p.parse_args())

