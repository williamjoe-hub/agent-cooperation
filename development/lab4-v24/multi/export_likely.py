"""Bundle local observation encoders and the fitted action-likelihood ensemble."""
import mbench
import likely
import inspect,sys,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
def export():
    arr={}
    for j,group in enumerate(likely.net()):
        for u,(weights,temp,noise) in enumerate(group):
            k='p%d_%d_'%(j,u)
            for t,v in enumerate(weights):arr[k+str(t)]=v
            arr[k+'scale']=np.array([temp,noise])
    np.savez(D/'likelihood24.npz',**arr)
    lines='''"""Cumulative predictive log likelihood of compatible actions from visible transitions.

The models are local supervised policies from the training pool. Geometry and
the current public state determine the menu. Entries in Est.cum are balanced,
delivery, patient, pose, distance, direct in this order. All history is local
to the current episode.
"""
from functools import lru_cache
from pathlib import Path
import math
import numpy as np
from dynamics import step
from cross import routes
from sense24 import rule

NEUTRAL = (0.,)*9

@lru_cache(2)
def load(path):
    with np.load(path,allow_pickle=False) as arr:
        def member(g,u):
            k='p%d_%d_'%(g,u)
            w=tuple(arr[k+str(t)] for t in range(6))
            temp,noise=arr[k+'scale'].tolist()
            return w,temp,noise
        return tuple(tuple(member(g,u) for u in range(3)) for g in range(3))

@lru_cache(1)
def net():
    return load(Path(__file__).with_name('likelihood24.npz'))

'''
    lines+=inspect.getsource(likely.encode_menu)+'\n'
    lines+=inspect.getsource(likely.feature)+'\n'
    lines+=inspect.getsource(likely.movement)+'\n'
    lines+=inspect.getsource(likely.Est).split(' def select(')[0].replace(
        'def __init__(self):','def __init__(self,models=None):\n  self.models=models if models is not None else net()').replace(
        'movement(k,o,j,t-1,net(),acts)','movement(k,o,j,t-1,self.models,acts)')
    (D/'likelihood24.py').write_text(lines,encoding='utf-8')
    import likelihood24 as v
    assert v.Est().n==0
    k=mbench.kitchen(mbench.initial(mbench.public()[9],1))
    z=mbench.encode(k,mbench.initial(mbench.public()[9],1))
    for b in range(6):
        z1,_=mbench.step(k,z,1,b)
        a=likely.Est()
        a.obs(k,z,z1,0,1,1)
        e=v.Est()
        e.obs(k,z,z1,0,1,1)
        assert e.cum==a.cum
    print('OK',len(lines),(D/'likelihood24.npz').stat().st_size)
if __name__=='__main__':export()
