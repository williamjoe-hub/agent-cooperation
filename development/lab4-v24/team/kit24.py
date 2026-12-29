"""Self-play development harness. V22-S baseline plus earlier tail snapshots.
Only reconstruct the deterministic game from current observations.
"""
from pathlib import Path
import sys,zlib,pickle,time,json
D=Path(__file__).resolve().parent
S=D.parent/'base'
G=D.parents[1]
sys.path[:0]=[str(D),str(S),str(G/'lab4-v9/src')]
from dynamics import step,decode,encode,initial
from arena.maps import generate
from core import kitchen
def prev(family,i,train=True):
    k='dev'if train else'holdout'
    return pickle.loads(zlib.decompress((G/f'lab4-v22/pair/cache/{k}-{family}-{i}.bin').read_bytes()))
def replay(k,z,path):
    for t,(a,b)in enumerate(path):
        v,d=step(k,z,a,b)
        yield t,z,v,d,(a,b)
        z=v
def events(k,z,path):
    ret=[[],[]];coord={}
    for s,targets in [('O',k.onions),('B',k.plates),('X',k.goals),('P',k.pots),('C',k.counters)]:
        for j,p in enumerate(targets):
            coord[p]=s if s not in ['C','P']else str(j)if s=='P'else f'C{p}'
    for t,state,v,d,actions in replay(k,z,path):
        for i,a in enumerate(actions):
            if a!=5 or state[2+i]==v[2+i]:continue
            pose=state[i]
            cell=pose//4+(-k.w,k.w,1,-1)[pose%4]
            ret[i].append((t,coord[cell],pose,v[2+i]))
    return ret
if __name__=='__main__':
    for f in sys.argv[1:]:
        for i in range(6):
            rec=prev(f,i)
            k=kitchen(initial(rec['layout'],0))
            print(f,i,*rec['layout']['grid'],sep='\n')
            print('costs',[[k.link[src,j]for j in k.pots] for src in k.onions+k.plates+k.goals], 'scores',rec['new'])
            z,path,opt=rec['sample'][rec['new'].index(max(rec['new']))]
            print('start',z)
            for role,ev in enumerate(events(k,z,path)):
                print(role, ' '.join(f'{t}{s}'for t,s,*_ in ev if t<133), '... total',len(ev))
