from setup30 import *
import collections
import argparse
def cook():
    groups=collections.defaultdict(list)
    blob={}
    for root in (V,HOME):
        for f in (root/'studies/fires').glob('*.npz'):
            ix,actor,gate=f.stem.split('-')
            r=int(ix)
            m=[4,2,1,0,3][r%5]
            with np.load(f,allow_pickle=False) as g:
                arr=g['delta'].astype('i2')
                if r in blob:assert np.array_equal(blob[r],g['base'])
                else:blob[r]=g['base']
            groups[m,actor,int(gate)].append((r,arr))
    out={}
    keys={}
    for (m,a,t),lst in groups.items():
        if len(lst)!=8:continue
        data=np.stack([x for r,x in sorted(lst)])
        base=np.stack([blob[r]for r,x in sorted(lst)])
        out[f'v{m}_{a}_{t}']=data;out[f'b{m}']=base
    np.savez_compressed(HOME/'studies/cppgrid.npz',**out)
    print('valid policies',len(out)-4,flush=True)
def top(limit):
    src=np.load(HOME/'studies/cppgrid.npz')
    for m in [0,1,2,4]:
        rows=[];base=src[f'b{m}']
        for f in src.files:
            if not f.startswith(f'v{m}_'):continue
            a=src[f];s=a.sum(1)
            zeros=int((base+a==0).sum()-(base==0).sum())
            gains=a.reshape(8,4,8).sum((0,2))
            stable=float(a.sum()-max(s)*.85+.25*min(s)+.1*np.median(s)-2*zeros)
            rows.append((stable,int(a.sum()),f[3:],int((s>0).sum()),int((s<0).sum()),zeros,s.tolist(),gains.tolist()))
        print('family',m,len(rows))
        seen=set()
        for row in sorted(rows,reverse=True):
            name=row[2].rsplit('_',1)[0]
            if name in seen:continue
            seen.add(name)
            print('%5.1f %+d %s W%d L%d Z%+d '%row[:6],*row[6:])
            if len(seen)>=limit:break
if __name__=='__main__':
    if 'cook'in sys.argv:cook()
    top(5)
