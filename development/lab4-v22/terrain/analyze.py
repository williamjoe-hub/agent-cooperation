import gzip,sys,json
from pathlib import Path
import numpy as np
def records(sub='dev',mode=0):
    for p in sorted(Path('cache').glob(f'{sub}_*_{mode}.json.gz')):
        with gzip.open(p,'rt')as fd:v=json.load(fd)
        for j,r in enumerate(v['runs']):
            i=r['role']
            tr=r['trace']
            stat=[]
            for t,z in enumerate(tr[1:]):
                o=tr[t]
                stat.append([int(z[j//2 if False else i+2]!=o[i+2]),int(z[3-i]!=o[3-i]),min(z[4])==0,z[3-i]==9,z[2+i]==9,z[i]//4==o[i]//4,z[1-i]//4==o[1-i]//4, z[3-i]==5,z[2+i]==5,z[2+i]==3,z[3-i]==3,z[2+i]==1,z[3-i]==1])
            yield v,r,j,np.array(stat).sum(0)
if __name__=='__main__':
    for v,r,j,a in sorted(records(*sys.argv[1:]),key=lambda x:x[1]['score'])[:24]: print(v['fam'][:4],v['seed'],v['who'],j,r['score'],a)

