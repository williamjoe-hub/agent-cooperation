"""Check the development logs and carry each topology gate through paired shots."""
from run import *
from screen import geometry
from importlib.util import spec_from_file_location,module_from_spec
from collections import Counter

def saved(name):
    path=D/(name+'.jsonl')
    if path.exists():return [json.loads(s) for s in path.read_text().splitlines()]
    return json.loads((D/'results.json').read_bytes())[name]

def main():
    test=saved("abl")+saved("corrected")
    assert len(test)==24
    z=json.loads((V.parent/'logs/zoo7.json').read_bytes())['rows']
    orig={(r['partner'],r['role']):r['orders'] for r in z if r['map']=='multiroom-64402' and r['role']!=-1}
    raw=json.loads((R/'logs/src-prior.json').read_bytes())
    ref={(r['partner'],r['role']):r['orders'] for r in raw['rows'] if r['map']=='multiroom-64402' and r['role']!=-1}
    s=spec_from_file_location("newpassage",D/'passage8.py')
    v=module_from_spec(s);s.loader.exec_module(v)
    info={}
    for mode in sorted(set(r['mode'] for r in test)):
        records=[r for r in test if r['mode']==mode]
        assert len(set((r['peer'],r['i']) for r in records))==len(records)==4
        for r in records:assert ref[r['peer'],r['i']]==r['prior']
        pairs=[(a,b) for r in records for a,b in zip(r['prior'],r['scores'],strict=True)]
        origpairs=[(a,b) for r in records for a,b in zip(orig[r['peer'],r['i']],r['scores'],strict=True)]
        if mode=='src':assert all(a==b for a,b in pairs)
        info[mode]=dict(n=len(pairs),before=sum(a for a,b in pairs),after=sum(b for a,b in pairs),
            delta=sum(b-a for a,b in pairs),unchanged_from_v7s=sum(a==b for a,b in origpairs),
            wins=sum(b>a for a,b in pairs),ties=sum(a==b for a,b in pairs),losses=sum(b<a for a,b in pairs))
    print(info)
    raw_tests=json.loads((D.parent/'gener8/trials.json').read_bytes())
    results={}
    for label,baseline in [('pocket','checkrelease'),('extra','extra')]:
        old={(r['g'],r['name'],r['i']):r for r in raw_tests[baseline] if r['mode']=='base'}
        new={(r['g'],r['name'],r['i']):r for r in raw_tests[label] if r['mode']=='pocket'}
        assert set(old)==set(new)
        detail={};n=0
        for key in old:
            b=old[key];c=new[key]
            assert b['seed']==c['seed']
            k=kitchen(initial(generate('multiroom',b['g']),0))
            gate=v.difficult(k)
            diff=sum(c['scores'])-sum(b['scores'])
            item=detail.setdefault(b['g'],dict(inbound=geometry(k)[0],active=gate,original=0,kept=0))
            item['original']+=diff
            item['kept']+=diff if gate else 0
            n+=b['N']
        results[label]=dict(n=n,before=sum(x['original'] for x in detail.values()),after=sum(x['kept'] for x in detail.values()),maps=detail)
        print(label,n,results[label]['before'],results[label]['after'])
    (D/'results.json').write_text(json.dumps(dict(abl=saved('abl'),corrected=saved('corrected'),replay=info,gate_projection=results),indent=1),encoding='utf8')
if __name__=='__main__':main()
