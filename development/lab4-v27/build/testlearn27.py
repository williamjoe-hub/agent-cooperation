"""Matched state diagnostic for compact, primitive and task actors."""
import duel27, fork27, train27, argparse
from lab27 import *
def families(name,m):
    keys=('fresh','freshmid') if name=='stove' else ('mid','ppo','pg','cold','hand','vpg','held')
    return {k:v for k,v in duel27.bench27.names(name,m).items()if k in keys}
def actor(m,name):
    if name.startswith('spar'):return duel27.source(m,name)
    return load26(m,name)
load26=train27.file
fork27.file=train27.file=actor
fork27.getfamilies=families
def work(a):
    guard(a.guard);m=a.m
    instances={}
    for name in a.nets:
        out=train27.ACT/name
        options=read(out/'current.json')['config']
        assert options['m']==m
        method=options['method']
        if method not in instances:
            fork27.lib=lambda _,method=method:train27.lib(method)
            x=fork27.Roller(m,name=a.study)
            instances[method]=x
        x=instances[method];cfg=a.cfg
        if method=='flick27':cfg=[0]
        ts=a.at or sorted(map(int,read(out/'current.json')['checkpoints']))
        for at in ts:
            for t in a.times:
                for c in cfg:
                    x.run(name,at,t,c,a.study)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('m',type=int);p.add_argument('nets',nargs='+')
    p.add_argument('--study',default='chalk');p.add_argument('--cfg',type=int,nargs='+',default=[0,1])
    p.add_argument('--at',nargs='+',type=int);p.add_argument('--times',nargs='+',default=['21'])
    p.add_argument('--guard',default=4680,type=int)
    work(p.parse_args())
