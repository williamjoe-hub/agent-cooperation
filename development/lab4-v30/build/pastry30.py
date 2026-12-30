"""Verified alternative coordinated trajectories for a known split kitchen."""
from functools import lru_cache
from pathlib import Path
from dynamics import encode
import numpy as np
@lru_cache(1)
def skill(name):
    with np.load(Path(__file__).parent/('duet30_'+name+'.npz'),allow_pickle=False)as d:
        return {tuple(row):seq.tobytes()for row,seq in zip(d['coords'].tolist(),d['moves'])}
@lru_cache(1)
def commands():return tuple(divmod(i,6)for i in range(36))
def select(e,obs,name):
    if e.surface24!=3 or obs['step'] or not e.plan:return
    z=encode(e.k,obs)
    if z[2:]!=(1,1,(23,23),()):return
    seq=skill(name).get(z[:2])
    if seq is None:return
    table=commands()
    e.plan=tuple(table[c]for c in seq)

