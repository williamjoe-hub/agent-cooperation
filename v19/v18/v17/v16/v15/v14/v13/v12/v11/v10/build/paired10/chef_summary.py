"""Summarize the paired chef-side diagnostics and compare intervention timing."""
from report import D,rows
from collections import defaultdict
import numpy as np,json
def totals(group):
    modes=list(group[0]['rows'])
    scores=np.array([sum(r['rows'][m]['scores']) for m in modes for r in group]).reshape(len(modes),-1).sum(axis=1)
    loss=np.array([r['rows']['0']['lost'] for r in group]).sum(axis=0)
    return dict(n=sum(2*r['n'] for r in group),orders=dict(zip(modes,scores.tolist())),gains=dict(zip(modes,(scores-scores[0]).tolist())),ready=int(loss[0]),without_plate=int(loss[1]),loose_plate=int(loss[2]),split=int(loss[3]))
if __name__=='__main__':
    out={}
    for tag in ['cook','rescue','chef_valid']:
        data=rows(tag)
        out[tag]=dict(all=totals(data),peer={name:totals([r for r in data if r['name']==name]) for name in sorted(set(r['name'] for r in data))})
        print(tag,out[tag])
    (D/'chef_summary.json').write_text(json.dumps(out,indent=2))
