from pathlib import Path
import json,sys,numpy as np
D=Path(__file__).resolve().parent
def data(tag):return [json.loads(r) for r in (D/(tag+'.jsonl')).read_text().splitlines()]
def report(tag,detail=False):
    items=data(tag)
    if not items:return
    modes=list(items[0]['rows'])
    print(tag,modes)
    out=[]
    for item in sorted(items,key=lambda x:(x['idx'],x['user'])):
        rr=item['rows']
        stats=np.array(rr['0']['stats'])
        scores=np.array([rr[m]['scores'] for m in modes])
        gain=scores-scores[0]
        out.append(scores)
        if detail:
            sm=' '.join(f'{k:.2f}' for k in stats[stats[:,1]==399].mean(axis=0)[2:6])
            print(f"{item['idx']} {item['user']:7}",scores[0].sum(),gain.sum(axis=1),sm)
    a=np.concatenate(out,axis=1)
    print('pairs',a.shape[1],a.sum(axis=1), 'gain',(a-a[0]).sum(axis=1), (a-a[0]).mean(axis=1).round(3), 'wins', (a>a[0]).sum(axis=1),'loss',(a<a[0]).sum(axis=1))
for tag in sys.argv[1:]:report(tag,True)
