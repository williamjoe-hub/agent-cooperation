"""Combine validated unchanged conditions with direct replays of both affected layouts."""
from copy import deepcopy
from pathlib import Path
from scores7 import R,V,read_json,write_json,ev,z,results,zoo_stats,h,panel,names,track,cross
from polish7 import D

def paired(ref,new,version):
    values=track(ref,new,'before')
    for row in values.values():
        row['stable']=row.pop('v7')
        row[version]=row.pop('before')
    return values

def summarize():
    sel=read_json(D/'selection.json')
    tests=read_json(D/'tests.json')
    assert tests['archive']==sel['archive']==ev.sha(D/'oj.zip')
    assert tests['script']==ev.sha(R/'build/polish7.py') and sel['source']==ev.sha(R/'oj.zip')
    orig={p:read_json(R/'logs'/(p+'7.json')) for p in ('rules','zoo','neural')}
    assert all(t['archive']==sel['source'] for t in orig.values())
    assert len(tests['trials'])==14
    new=deepcopy(orig)
    extra={'v7':[],'stable':[]}
    both=0
    for rec in tests['trials']:
        rows=rec['rows']
        nm=rec['suite']
        idx=rec['index']
        m=orig[nm]['maps'][idx]
        assert idx in sel['affected'] and all(r['map']==m['id'] for r in rows)
        base=[j for j,k in enumerate(orig[nm]['rows']) if k['map']==m['id']]
        for i,x in zip(base,rows,strict=True):
            old=orig[nm]['rows'][i]
            assert all(old[k]==x[k] for k in ('map','partner','role','family','split','random_spawn','swap_starts'))
            for key in ('env_seeds','seeds0','seeds1'):
                assert x[key]==[v+4700000*rec['extra'] for v in old[key]]
            if rec['extra']:
                if x['role']!=-1:extra[rec['candidate']].append(x)
            else:
                assert rec['candidate']=='stable'
                new[nm]['rows'][i]=x
                both+=len(x['orders'])
    assert both==512 and all(len(v)==16 for v in extra.values())
    for dd in new.values():dd['hashes']=sel['hashes']
    out=dict(archive=tests['archive'],direct=both,identical=4480-both,fresh=paired(extra['v7'],extra['stable'],'v7'))
    t=new['zoo']
    a=new['rules']
    u=new['neural']['rows']
    for ver,root in [('v5',V/'v5'),('v6',V),('v7',R)]:
        if ver=='v7':
            baseline,z0,h0=orig['rules'],orig['zoo'],orig['neural']['rows']
        else:baseline,z0,h0=panel(root,ver)
        rules=results.summarize(a,baseline)
        zoo=zoo_stats.compare(z0,t,z.plan())
        learned=paired(cross(z0,h0),cross(t,u),ver)
        def score(v):
            return {ver:v['v5'],'stable':v['v6'],'delta':v['delta'],'ci95':v['ci95']['delta']}
        out[ver]=dict(rules=rules['scores'],rules_delta=rules['delta']['scores'],zoo=score(zoo['b']),
                  estimates=dict(public_self=score(zoo['public']['self']),public_cross=score(zoo['public']['cross']),new_transfer=score(zoo['new']['transfer'])),
                  partners={k:score(t) for k,t in zoo['public']['partners'].items()},
                  neural=h.scores(u),learned=learned)
        print(ver,'B',out[ver]['zoo'],'cross',out[ver]['estimates']['public_cross'],'orders',learned['all']['net'])
    out['timings']=zoo_stats.timing([r for t in tests['trials'] if t['candidate']=='stable' for r in t['rows']],dict(seconds=tests['seconds'],workers=tests['workers'],cached=0))
    print('fresh',out['fresh']['all'])
    write_json(D/'summary.json',out)
if __name__=='__main__':summarize()

