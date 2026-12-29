from cases22 import *
def examine(fn):
    d=pickle.loads(zlib.decompress(fn.read_bytes()))
    m=d['layout']
    k=kitchen(initial(m,0))
    z,path,opt=d['sample'][0]
    event=[]
    s=[[],[]];it=0;late=0
    for t,(a,b) in enumerate(path):
        q,inc=step(k,z,a,b)
        for i in [0,1]:
            if z[i+2]!=q[i+2]:
                c=z[i]//4+(-k.w,k.w,1,-1)[z[i]%4]
                if c in k.counters:it+=1
                diff=t+1
                if s[i]:
                    dt,state=s[i][-1]
                    diff-=dt+k.dist[c][state]
                    late+=diff
                s[i].append((t+1,q[i]))
        if inc:
            event.append(t+1)
        z=q
    print(fn.stem,d['new'][0],len(path),len(event),'idle',late,'counters',it,'pots',k.pots,'cost',list(k.pot_cost.values()),np.diff(event))
if __name__=='__main__':
    import numpy as np
    for f in sorted((D/'cache').glob('dev*.bin')):examine(f)

