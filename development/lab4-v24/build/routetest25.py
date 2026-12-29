"""Reject invalid response aliases before the archive is written."""
from types import SimpleNamespace
from itertools import product
import importlib.util,sys
import numpy as np
def validate(src,model):
    required={0:(3,4,6,10),1:(3,6,9,10,13),4:(3,4,5,10,15,16),5:(3,4,5),6:(9,10,16),7:(4,6,9,10,11,13),9:(10,)}
    with np.load(src/'response24.npz',allow_pickle=False)as f:
        for m,choices in required.items():
            for g in choices:
                tag=f'{m}_{g}'
                assert tag in model,('missing table',tag)
                assert model[tag]['entries']>0
                for side in ('g','a','k'):assert side+tag in f.files
    spec=importlib.util.spec_from_file_location('check_guide',src/'guide24.py')
    guide=importlib.util.module_from_spec(spec)
    sys.path.insert(0,str(src))
    try:spec.loader.exec_module(guide)
    finally:sys.path.pop(0)
    for m in (0,1,6):
        for t,g,idx in product((14,50,120,256),range(4),range(6)):
            e=SimpleNamespace(track24=SimpleNamespace(t=t,drought=32),sense24=SimpleNamespace(loss=[t]*3))
            w=SimpleNamespace(since=41,stat=SimpleNamespace(features=lambda:[.1]*6))
            p=[.025]*6;p[idx]=.875
            choice=guide.option(e,w,m,g,p,lambda:-1,int(m==1))
            if choice!=-1:assert f'{m}_{choice}'in model,('unreachable response',m,g,idx,choice)
    print('response index validated',flush=True)
