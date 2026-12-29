"""Check only the archived results with Python's standard library."""
from pathlib import Path
import json,zipfile,hashlib,statistics
ROOT=Path(__file__).resolve().parent
def sha(b):
    return hashlib.sha256(b).hexdigest()
def main():
    files=json.loads((ROOT/'archives.json').read_bytes())
    for f,h in files.items():
        assert sha((ROOT/f).read_bytes())==h
    protocol=json.loads((ROOT.parent/'protocol.json').read_bytes())
    with zipfile.ZipFile(ROOT/'replay.zip')as z:
        assert z.testzip() is None
        for f,h in protocol['files'].items():
            if f.startswith('rooms/supper/agent/'):
                assert sha((ROOT.parent/'agent'/Path(f).name).read_bytes())==h
            elif f.startswith('rooms/')and f.count('/')==1:
                assert sha(z.read(f[len('rooms/'):]))==h
        for n,h in protocol['new_bc'].items():
            assert sha(z.read('freshpool/'+n+'.npz'))==h
        for n,h in protocol['new_warm'].items():
            assert sha(z.read('stockroom/'+n+'/rl9.npz'))==h
    with zipfile.ZipFile(ROOT/'scores.zip')as z:
        assert z.testzip() is None
        def read(f):return json.loads(z.read(f))
        tests=['base','delta','supper']
        sets={
            'warm':protocol['held_out_warm'],
            'bc':protocol['held_out_bc'],
            'scratch':[n for n in protocol['regression']if '-' in n],
            'rules':[n for n in protocol['regression']if '-' not in n],
        }
        for group,names in sets.items():
            arms=[[]for _ in tests]
            batch=condition=0.
            for name in names:
                for j,arm in enumerate(tests):
                    row=read(f'postcard/{name}-{arm}.json')
                    assert row['roles']==[0,1]
                    assert row['seeds']==[protocol['initial']+protocol['stride']*k for k in range(protocol['episodes_per_role'])]
                    assert len(row['orders'])==2*len(row['seeds'])
                    if j==2:
                        batch=max(batch,max(t[1]for t in row['times']))
                        condition=max(condition,max(t[0]for t in row['times']))
                    arms[j].extend(row['orders'])
            a,b,c=arms
            def record(v):
                diff=[x-y for x,y in zip(c,v)]
                return (sum(t>0 for t in diff),sum(t==0 for t in diff),sum(t<0 for t in diff))
            print(group,len(a),'orders',[sum(x)for x in arms],'means',[round(statistics.mean(x),5)for x in arms])
            print('vs anchor',record(a),'vs delta',record(b),'seconds [condition,batch]',round(condition,5),round(batch,5))
        for f in z.namelist():
            if not f.startswith('postcard/comparison-'):continue
            comparison=read(f)
            for path,h in comparison['files'].items():assert sha(z.read('postcard/'+path))==h
    print('verified')
if __name__=='__main__':main()
