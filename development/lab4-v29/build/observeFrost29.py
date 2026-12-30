from headroom29 import *
from remote29 import Reader
from types import SimpleNamespace
import collections
def main(st='chalk',m=0):
    _,files=getrows(st,m);k=kitchen(initial(terrain(m),0));e=SimpleNamespace(root24=BASE/'src',active=False)
    groups=collections.defaultdict(list)
    for f in files:
        msg=read(f.with_suffix('.json'));g=msg['group']
        log=np.load(f)['tr'].astype(int)
        anchor=WORK/'studies'/st/'gale+remoteTest29+0_frost_13_0_0'/(f.stem+'.json')
        y=np.array(read(anchor)['orders'])-np.array(msg['orders'])
        for i in range(2):
            for j,row in enumerate(log[i]):
                actor=Reader()
                for t,x in enumerate(row[:81]):
                    z=unpack(x,i,len(k.pots))
                    actor.listen(k,z,i,t,e,m)
                    w=actor.w;w.last=x[6]
                    if t in (12,17,23,32,43,60,80):
                        r,b,p,v,c=actor.probs
                        groups[g,t].append([p,v,c,b,r,w.fed,w.moved,w.nochange,w.jams,w.dry,min(w.bad),w.strong(6),y[i,j]])
    np.savez_compressed(WORK/'studies'/f'preface0{st}.npz',**{g+str(t):np.array(x)for (g,t),x in groups.items()})
if __name__=='__main__':
    for s in ('stove','chalk'):main(s)

