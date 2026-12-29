"""Geometry-conditioned stress banks. No policy scores participate in selection."""
from scenes24 import *
import culdesac24

def examples():
    dest=D/'alley-layouts.json'
    if dest.exists():return json.loads(dest.read_bytes())
    rows=[];labels=[]
    start=9301741
    for n in range(6000):
        spec=generate('multiroom',start+n)
        k=kitchen(initial(spec,0))
        candidates=culdesac24.alleys(k)
        ok=next((q for q in candidates.values()if q[3]>=3),None)
        if ok is not None:
            chain,p,safe,depth=ok
            if k.link[k.onions[0],p]>=k.link[k.onions[0],safe]+1:
                rows.append(spec)
                labels.append(dict(index=90+len(rows)-1,seed=start+n,depth=depth,
                    path=chain,station=p,alternate=safe,onion=k.onions[0],
                    direct=k.link[k.onions[0],p],other=k.link[k.onions[0],safe]))
        if len(rows)>=12:break
        if n%200==0:clear()
    assert len(rows)==12
    obj=dict(start=start,scanned=n+1,maps=rows,geometry=labels)
    dest.write_text(json.dumps(obj,indent=1))
    return obj
if __name__=='__main__':
    ex=examples()
    print('examined',ex['scanned'],'retained',len(ex['maps']),flush=True)
    print('distances',[(d['depth'],d['direct'],d['other'])for d in ex['geometry']],flush=True)
    if 'fit'in sys.argv:
        for j in range(90,102):
            # Independent actor seed, widths and training lengths for this bank.
            fixed.W=64+(j%3)*8;fixed.N=18+j%4;fixed.EPOCHS=20+j%3
            adjust.N=11+j%3;adjust.UPDATES=7+j%4
            if not (A/f'map{j}.json').exists():fixed.train(j,174099)
            if not (A/f'rl{j}.json').exists():adjust.fit(j,450981)
            clear()

