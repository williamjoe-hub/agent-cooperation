"""Compare V7 with the two frozen references on identical JAX conditions."""
import sys,json,hashlib,math,platform
from pathlib import Path
import numpy as np
from evaluate7 import V,R,S,z,h,b,ev,check,read_json,write_json
import zoo_stats,results
from collections import defaultdict

def names(d,old):
    if isinstance(d,dict):
        return {old if k=='v5' else 'v7' if k=='v6' else k:names(v,old) for k,v in d.items() if k!='notes'}
    if isinstance(d,list):return [names(v,old) for v in d]
    return d

def panel(root,ver):
    log=root/'logs'
    a=read_json(log/'final.json')
    t=read_json(V/'logs'/f'zoo-{ver}.json')
    u=read_json(log/'heldout-current.json')['rows'] if ver=='v5' else read_json(log/'legacy6.json')['suites']['heldout-current']
    return a,t,u

def track(ref,new,ver):
    peers=defaultdict(list)
    def key(r):
        return (r['map'],r['partner'],r['role'])
    a,b=({key(r):r for r in rows} for rows in (ref,new))
    assert set(a)==set(b) and len(a)==len(ref)==len(new)
    for k in a:
        u,v=a[k],b[k]
        for f in ['env_seeds','seeds0','seeds1','family','swap_starts','random_spawn','split']:
            assert u[f]==v[f],(k,f)
        assert len(u['orders'])==len(v['orders'])==16
        values=np.asarray([u['orders'],v['orders']])
        for s in ('all',u['partner'],'role'+str(u['role']),u['family'],u['split'],u['map']):
            peers[s].append(values)
    out={}
    for i,seq in peers.items():
        a,b=np.concatenate(seq,axis=1)
        d=b-a
        out[i]=dict(n=len(d),delta=float(d.mean()),net=int(d.sum()),wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),**{ver:float(a.mean()),'v7':float(b.mean())},zero=[int((a==0).sum()),int((b==0).sum())])
    return out

def cross(zoo,u):
    return u+[r for r in zoo['rows'] if r['role']!=-1]

def main():
    f=check()
    a,t,u=[read_json(R/f'logs/{n}7.json') for n in ('rules','zoo','neural')]
    for d in (a,t,u):
        assert d['hashes']==f and d['archive']==ev.sha(R/'oj.zip')
        assert d['evaluator']['evaluate7.py']==ev.sha(R/'build/evaluate7.py')
    out=dict(archive=a['archive'],wall=a['wall_seconds'],timings=zoo_stats.timing(a['rows']+t['rows']+u['rows'],a),
             tests={n:ev.sha(R/f'logs/{n}7.json') for n in ('rules','zoo','neural')})
    assert len(u['rows'])==20
    for ver,root in [('v5',V/'v5'),('v6',V)]:
        baseline,z0,h0=panel(root,ver)
        assert baseline['simulator']==a['simulator']
        rules=names(results.summarize(a,baseline),ver)
        zoo=names(zoo_stats.compare(z0,t,z.plan()),ver)
        old=h.scores(h0)
        nn=h.scores(u['rows'])
        x=track(cross(z0,h0),cross(t,u['rows']),ver)
        assert x['all']['n']==1920
        assert sum(k['n'] for n,k in x.items() if n in ('neural','team','hold','rush'))==1920
        out[ver]=dict(rules=rules,zoo=zoo,neural={ver:old,'v7':nn},learned=x)
        print(ver,'rules B',rules['scores']['b'],rules['delta']['scores']['b'],'zoo B',zoo['b']['v7'],zoo['b']['delta'],zoo['b']['ci95']['delta'])
        print('cross',zoo['public']['cross']['v7'],'neural',nn['aggregate'],x['all'])
    write_json(R/'logs/summary7.json',out)
if __name__=='__main__':main()

