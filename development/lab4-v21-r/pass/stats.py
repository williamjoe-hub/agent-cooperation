"""Summarize exact replays including episodes guaranteed unchanged by the trigger."""
import hashlib,json
from pathlib import Path

D=Path(__file__).resolve().parent
def read(name):
    return json.loads((D/(name+'.json')).read_bytes())
def key(r):
    return tuple(r[k]for k in ('m','p','i','s'))
def summary(rows):
    a,b=zip(*[(r['base'],r['d'])for r in rows])
    return dict(episodes=len(a),orders=[sum(a),sum(b)],gain=sum(b)-sum(a),
                zero=[a.count(0),b.count(0)],
                won=sum(x<y for x,y in zip(a,b)),
                lost=sum(x>y for x,y in zip(a,b)))
def merge(source,selected):
    records={key(r):r for r in read(selected)}
    assert len(records)==len(read(selected))
    rows=[]
    for r in read(source):
        v=records.pop(key(r),dict(base=r['d'],d=r['d']))
        assert v['base']==r['d']
        rows.append({k:q for k,q in r.items()if k not in ('steps','mode','lab','sw','b','a','still','ready')}|dict(base=r['d'],d=v['d']))
    assert not records
    return rows
if __name__=='__main__':
    data={}
    for name,base,result in [('development','dev','final'),('screen','val','verify')]:
        rows=merge(base,result)
        stats=dict(all=summary(rows),
             generated=summary([r for r in rows if r['m'].startswith('h')]),
             known=summary([r for r in rows if not r['m'].startswith('h')]),
             partner={p:summary([r for r in rows if r['p']==p])for p in sorted(set(r['p']for r in rows))},
             role=[summary([r for r in rows if r['i']==i])for i in (0,1)],rows=rows)
        print(name,stats['all'],stats['generated'],stats['known'])
        data[name]=stats
    data['module_sha256']=hashlib.sha256((D/'pass21.py').read_bytes()).hexdigest()
    (D/'comparison.json').write_text(json.dumps(data,indent=1))

