"""Check the four sample groups for repeated or isometric layouts."""
from setup26 import *
from collections import defaultdict
import hashlib
def canon(rows):
    a=np.array([list(r) for r in rows])
    return min(tuple(''.join(r) for r in b)for i in range(4)for b in (np.rot90(a,i),np.rot90(a,i)[:,::-1]))
def run():
    generate=generator()
    layouts=defaultdict(list)
    hashes={}
    for label in ('dev','hold','v25gold','hotold','multiold'):
        latest={}
        for file in sorted((WORK/label).glob('*.json')):
            row=json.loads(file.read_text())
            spec=generate(row['f'],row['m'])
            normalized=canon(spec['grid'])
            key=hashlib.sha256('\n'.join(normalized).encode()).hexdigest()
            latest[file.stem]=key
            layouts[key].append((label,int(file.stem)))
        hashes[label]=latest
    duos=[v for v in layouts.values()if len(v)>1]
    print('sample sizes',[(k,len(v))for k,v in hashes.items()],'duplicates',duos)
    (WORK/'grids26.json').write_text(json.dumps(dict(groups=hashes,duplicates=duos),indent=1))
if __name__=='__main__':run()
