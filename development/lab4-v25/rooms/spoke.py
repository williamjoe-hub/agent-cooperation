from rotor import branch
from judgement import expected
from markers import paper
from outlet import Planner as Warm
from dynamo import Planner as Serve
class Consensus:
    def __init__(self,c):
        self.c=c;self.n=0;self.peak=0;self.position=0;self.prob=0
    def choice(self,row,skills):
        t,err=row[0],row[1]
        if not expected(t):return
        bc,warm,share,idle=skills
        d=bc+idle;c=self.c
        lim=(.06,.03,.015,.08,.12,.07,.18,.09,.05,.13)[c]
        minimum=(16,16,16,18,18,20,18,21,18,21)[c]
        need=(2,1,1,3,2,2,3,2,2,2)[c]
        self.n=self.n+1 if d<lim and err>.11*t and row[16]<500 else 0
        if self.n<need or t<minimum:return
        return share
def cut(k,tr,level):
    d=Consensus(level)
    for t,row,skills in paper(k,tr):
        share=d.choice(row,skills)
        if share is not None:return t,share
    return 400,0.
def policy(k,tr,mode):
    cutpoint,prob=cut(k,tr,mode%10)
    return cutpoint,(mode,prob)
def Planner(settings):
    mode,prob=settings
    if prob>.50:return Serve((4053,45,42,58,5053,43,53,3,0,49)[mode//10%10])
    return Warm(mode//100)

