"""Extra previously generated handoff rooms that did not train these agents."""
from spot29 import *
import spot29
from coastmates25 import make,policy
def plans(label,m):
    j=(m-43)//5
    assert 24<=j<42
    v=policy(j)
    who=[f'live{v}-{a}'for a in (0,64,96)]
    return m,dict(ppo=who,bc=[BC[(m//5+1)%6]],rule=[bench25.RULES[(m//5)%3]])
if __name__=='__main__':
    tag,*keys=sys.argv[1:]
    spot29.getroster=plans
    opt=argparse.Namespace(tag=tag,pool='public',maps=list(range(163,253,5)),offset=0,mod=1,family=None,groups=keys or ['ppo','bc','rule'],path='seaside',n=4,seed=286371298,guard=2680,light=tag!='gale')
    spot29.main(opt)

