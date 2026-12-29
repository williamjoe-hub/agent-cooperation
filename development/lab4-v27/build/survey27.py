"""A new development batch of generated maps; no policy training on these layouts."""
from lab27 import *
import bench25,bench27,landscape27 as land
from relaymates import terrain
from outreach27 import work
before,geo,orig=bench27.names,bench27.geometry,bench25.file
def instance(r):
    return 2170+5*r+(1,2,4,0)[r%4],88+(r*5+r//4)%4
def team(study,r):
    if study!='survey':return before(study,r)
    _,v=instance(r)
    return {'bc':[bench27.BC[(r*3+r//4)%6]],'rule':[bench27.RULES[(r+r//8)%3]],'rules':list(bench27.RULES),
        'ppo':['survey%d-%d'%(v,at)for at in (0,64,96)]}
def spec(study,r):
    if study!='survey':return geo(study,r)
    i,v=instance(r)
    return i,terrain(i)
def model(i,n):
    if n.startswith('survey'):
        v,t=n[6:].split('-')
        return D27/'partners'/f'peer_{i}_{v}'/f'net{t}.npz'
    return orig(i,n)
def register():
    land.population=bench27.names=team
    land.geometry=bench27.geometry=spec
    land.file=bench27.file=bench25.file=model
register()
if __name__=='__main__':
    if sys.argv[1]=='partners':
        for j in range(*map(int,sys.argv[2:])):work(*instance(j),4430)
    elif sys.argv[1]=='branch':
        import group27
        group27.geometry=spec
        from types import SimpleNamespace
        i,n,which=sys.argv[2:]
        nets={0:['violet1440','violet2880'],1:['saddle1440','saddle2880','port2100'],2:['boreal2880','port4800','tempest2880'],3:['lens1800','saddle2880']}
        for s in map(int,which):
            a=SimpleNamespace(study='survey',maps=list(range(s,48,4)),mod=int(n),offset=int(i),fam=(0,1,2,4),guard=4250,nets=nets[s],t=21,modes=(0,1,2,6))
            group27.run(a)
    else:bench27.run(bench27.args())

