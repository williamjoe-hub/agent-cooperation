"""Verify that final layouts were not used in any previous screen."""
from run import D,R,generate,kitchen,initial,lab9
import shortcut10 as candidate
from types import SimpleNamespace
import json,hashlib
def data(tag):return json.loads((D/(tag+'.json')).read_bytes())['rows']
def geometry(code):
    return generate('multiroom' if code.startswith('m') else 'bottleneck',int(code[1:]))
def grid(code):return tuple(geometry(code)['grid'])
if __name__=='__main__':
    ref={grid(r['board']) for tag in ('first','second','roles','adapt','transfer_valid') for r in data(tag)}
    ref.update(tuple(s['grid']) for s in lab9.public())
    review=data('final')
    boards={r['board'] for r in review}
    assert len(boards)==8 and len({grid(b) for b in boards})==8
    assert not ref.intersection(grid(b) for b in boards)
    assert all(candidate._counters(kitchen(initial(geometry(b),0))) for b in boards)
    assert all(candidate.adjust(SimpleNamespace(unseen=False),None,300,u)==u for u in range(6))
    pairs=[(a,b,e) for row in review for a,b,e in zip(row['rows']['0']['scores'],row['rows']['20']['scores'],row['rows']['20']['edits'])]
    assert len(pairs)==64
    assert all(a==b or e for a,b,e in pairs)
    out=dict(pairs=len(pairs),reference=sum(a for a,b,e in pairs),candidate=sum(b for a,b,e in pairs),
             wins=sum(a<b for a,b,e in pairs),losses=sum(a>b for a,b,e in pairs),ties=sum(a==b for a,b,e in pairs),
             changed=sum(e>0 for a,b,e in pairs),actions=sum(e for a,b,e in pairs),boards=sorted(boards),
             archive=lab9.freeze(R/'base'),module=lab9.sha(D/'shortcut10.py'))
    print(out)
    (D/'summary.json').write_text(json.dumps(out,indent=2))
