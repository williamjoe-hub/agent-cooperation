"""Summarise paired orders and replay compact tests from their saved settings."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

D = Path(__file__).resolve().parent
MODES = {'start':1,'gen':1,'score':2,'turn':7,'close':17,'match':23,'new':23,'confirm':111,'stress':111}

def summary(records):
    records=list(records)
    a = [v for x,_ in records for v in x]
    b = [v for _,y in records for v in y]
    assert len(a) == len(b) and len(a) > 0
    changes = [y-x for x,y in zip(a,b)]
    return dict(pairs=len(a),base=sum(a),candidate=sum(b),net=sum(changes),
                delta=sum(changes)/len(a),wins=sum(c>0 for c in changes),
                ties=changes.count(0),losses=sum(c<0 for c in changes))

def audit(tag, replay=False, workers=4):
    loaded = json.loads((D/(tag+'.json')).read_text(encoding='utf8'))
    cfg=loaded['config']
    assert cfg['tag']==tag
    if replay:
        cmd=[sys.executable, '-B', str(D/'study.py'),tag+'-repeat']
        for key in ('maps','partners','modes','n','seed'):
            cmd.append('--'+key)
            values=cfg[key] if isinstance(cfg[key],list) else [cfg[key]]
            cmd.extend(map(str,values))
        cmd.extend(['--workers',str(workers)])
        subprocess.run(cmd,check=True)
        replayed=json.loads((D/(tag+'-repeat.json')).read_text(encoding='utf8'))
        assert [r['rows'] for r in loaded['results']]==[r['rows'] for r in replayed['results']]
    pairs={}
    all_modes={mode:[] for mode in cfg['modes'][1:]}
    for r in loaded['results']:
        comparable={x['mode']:x['orders'] for x in r['rows']}
        assert list(comparable)==cfg['modes']
        assert all(len(x)==2*cfg['n'] for x in comparable.values())
        key=(r['idx'],r['name'])
        assert key not in pairs
        for mode in all_modes:
            all_modes[mode].append((comparable[0],comparable[mode]))
        if tag=='confirm':
            assert r['rows'][1]['mode']==23 and r['rows'][2]['mode']==111
            for k in ('orders','stops','gap'):
                assert r['rows'][1][k]==r['rows'][2][k]
        pairs[key]=(comparable[0],comparable[MODES[tag]])
    assert set(pairs)=={(idx,name) for idx in cfg['maps'] for name in cfg['partners']}
    return dict(mode=MODES[tag],total=summary(pairs.values()),
                by_mode={mode:summary(rows) for mode,rows in all_modes.items()},
                by_map={idx:summary(x for key,x in pairs.items() if key[0]==idx) for idx in cfg['maps']},
                by_partner={name:summary(x for key,x in pairs.items() if key[1]==name) for name in cfg['partners']})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--replay', action='store_true')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('tags',nargs='*')
    args=p.parse_args()
    stats={}
    for tag in args.tags or MODES:
        stats[tag]=audit(tag,args.replay,args.workers)
        print(tag,stats[tag]['total'])
    if not args.tags:
        (D/'analysis11.json').write_text(json.dumps(stats,indent=1),encoding='utf8')
