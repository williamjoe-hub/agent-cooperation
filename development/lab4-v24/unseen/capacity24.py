"""Order-time lower estimate excluding interference and the partner's routing choices."""
from bench import *
from cross import transfer
import freight24 as f

def work(k):
    o,b,g=k.onions[0],k.plates[0],k.goals[0]
    candidates=[]
    def link(src,dst):
        return min([k.link[src,dst]]+[k.link[src,c]+k.link[c,dst]for c in k.counters])
    for p in k.pots:
        q=3*link(o,p)+link(b,p)+link(p,g)
        q+=min(3*k.link[p,o]+k.link[g,b],2*k.link[p,o]+k.link[p,b]+k.link[g,o])
        candidates.append(q)
    return candidates

def main():
    for j in range(*map(int,sys.argv[1].split(':'))):
        k=core.kitchen(initial(layout(j),0))
        ab=work(k)
        opt=800/min(ab)
        arg=lambda v:read(trial(j,RULES[j%3],2,v))
        d=arg(sys.argv[2])
        a=np.mean(d['scores'])
        b=np.mean(arg('team')['scores'])
        print(j,FAMS[j%4][:3],f.kind(k),list(f.layout(k).work.values()),ab,len(transfer(k)),
              round(opt,1),b,a,round(a/opt,2),round(a-b,2),round(opt-a,1),flush=True)
if __name__=='__main__':main()
