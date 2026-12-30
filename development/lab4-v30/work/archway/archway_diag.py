from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import json
ROOT=Path(__file__).resolve().parents[3]
SETS=[(29,'chalk','gale'),(29,'rust','gale'),(27,'stove','base')]
SPEC=json.loads((ROOT/'lab4-v26/public-maps.json').read_bytes())[9]
for n,row in enumerate(SPEC['grid']):print(' '.join(str(9*n+i) if c==' ' else ' '+c for i,c in enumerate(row)))
FLOOR={i for i,c in enumerate(''.join(SPEC['grid'])) if c==' '}
def load():
    for ver,ds,base in SETS:
        folder=ROOT/f'lab4-v{ver}/studies/{ds}/{base}'
        for path in sorted(folder.glob('9-*.npz')):
            with np.load(path,allow_pickle=False) as f: tr=f['tr']
            cfg=json.loads(path.with_suffix('.json').read_bytes())
            for i,rows in enumerate(tr):
                for j,h in enumerate(rows):
                    yield (ds,path.stem[2:],i,j),cfg.get('group','raw'),h
def display(h,start=0,end=400):
    for t in range(start,end):
        r=h[t];p,q=r[0]//4,r[1]//4
        print('%3d %2d%s%s%s %2d%s%s%s %2d %2d %2d'%(t,p,'udrl'[r[0]%4],'- -o b   s'[r[2]],'UDRL.I'[r[6]],q,'udrl'[r[1]%4],'- -o b   s'[r[3]],'UDRL.I'[r[7]],*r[4:6],r[19]),'x'if r[12] or r[13] else ' ',','.join(map(str,r[20:][r[20:]!=0])))
def chain(f):
    b=np.diff(np.r_[0,f,0]);return zip(np.where(b==1)[0],np.where(b==-1)[0])
def stats():
    partners=defaultdict(Counter)
    pair=Counter();loc=Counter();bad=defaultdict(Counter);examples=[]
    for key,g,h in load():
        ds,name,i,j=key
        record=partners[ds,name];record['n']+=1;record['orders']+=h[:,10].sum();record['zero']+=int(not h[:,10].sum());record['min']=min(record.get('min',100),h[:,10].sum())
        pp=h[:,0]//4;qq=h[:,1]//4;collision=h[:,12:14].max(axis=1)
        pair.update(zip(pp[collision>0],qq[collision>0]))
        record['collision']+=collision.sum()
        record['me']+=h[:,12].sum();record['him']+=h[:,13].sum()
        changed=((h[:,2]!=h[:,8])|(h[:,3]!=h[:,9]))
        served=((h[:,2]==9)&(h[:,8]==1))|((h[:,3]==9)&(h[:,9]==1))|((h[:,2]==5)&(h[:,8]==9))|((h[:,3]==5)&(h[:,9]==9))|((h[:,2]==3)&(h[:,8]==1)&np.isin(h[:,16],[6,32]))|((h[:,3]==3)&(h[:,9]==1)&np.isin(h[:,17],[6,32]))
        for a,b in chain((h[:,15]==1)&(h[:,3]==h[:,9])):
            if b-a>=15:
                loc[qq[a],h[a,3]]+=b-a
        for a,b in chain(1-served):
            if b-a<35:continue
            c=collision[a:b].sum()
            p=Counter(pp[a:b]).most_common(1)[0]
            q=Counter(qq[a:b]).most_common(1)[0]
            record['dry']+=b-a
            prox=np.min(abs(pp[a:b]-qq[a:b]))
            if c>=2 or prox<2:
                record['jamdry']+=b-a
                bad[p[0],q[0]][h[a,2],h[a,3]]+=b-a
                examples.append((b-a,key,a,b,p,q,c,h[a,2:6].tolist(),h[:,10].sum(),g))
    for k,v in partners.items():
        print('%7s %-14s'%(k[0],k[1]),'%4d %5.2f %2d %2d %6.2f %6.2f %6.2f %6.2f %6.2f'%(v['n'],v['orders']/v['n'],v['min'],v['zero'],*[v[z]/v['n'] for z in ('collision','me','him','dry','jamdry')]))
    print('collisions',pair.most_common(30));print('long standstill',loc.most_common(25))
    print('jams',[(p,sum(bad[p].values()),bad[p].most_common(2)) for p in sorted(bad,key=lambda z:-sum(bad[z].values()))[:25]])
    for e in sorted(examples,reverse=True)[:28]:print(e)
if __name__=='__main__':stats()
