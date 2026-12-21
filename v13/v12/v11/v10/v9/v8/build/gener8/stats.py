import json,sys,numpy as np
from pathlib import Path
from collections import defaultdict
D=Path(__file__).resolve().parent
def read(names):
    out={}
    for file in names:
        rows=(D/(file+'.jsonl'))
        lines=rows.read_text().splitlines() if rows.exists() else [json.dumps(r) for r in json.loads((D/'trials.json').read_bytes())[file]]
        for row in lines:
            r=json.loads(row)
            for j, (score,flags) in enumerate(zip(r['scores'],r['flags'])):
                key=(r['family'],r['name'],r['g'],j,r['i'],r['seed'])
                out[key,r['mode']]=[score,*flags]
    return out
if __name__=='__main__':
    out=read(sys.argv[1:])
    agg=defaultdict(list)
    for (key,m),v in out.items():
        if (key,'base') in out:agg[key[0],key[1],m].append(np.asarray([out[key,'base'],v]))
    print('fam partner mode n score diff zro (active special wait still mate own onion mateonion deliv matedeliv static wander error errgreedy plate plate)')
    for k,v in sorted(agg.items()):
        a,b=np.asarray(v).transpose(1,0,2)
        print(' '.join(k),len(b),round(b.mean(0)[0],3),int(b[:,0].sum()-a[:,0].sum()),sum(b[:,0]==0),b.mean(0)[1:].round().astype(int))

