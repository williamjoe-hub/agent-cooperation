"""Assemble the self-contained runtime module from the current solver experiments."""
import sys
from pathlib import Path
root=Path(__file__).resolve().parent

def read(name):
    return (root/(name+'.py')).read_text(encoding='utf-8-sig')
header='''"""Plan cooperative event schedules over sets of collision-free joint poses.

A state stores the last actor's pose, compatible positions of the other
cook, the two inventories, pot timers, and at most one outstanding pass.
Only the static interaction graph is warmed across the opening moves.
"""

from functools import lru_cache
from heapq import heappush, heappop
import numpy as np
from dynamics import step, encode
from joint11 import options
from transfer8 import eligible, realized
from early24 import Team as Prior
'''

def memoize(s,method,cache,args,result,limit=0):
    sig='    def '+method+'(self, '+args+'):'
    if sig not in s:sig='    def '+method+'(self,'+args+'):'
    assert sig in s,sig
    start=s.index(sig)+len(sig)
    end=s.index('\n    def ',start)
    block=s[start:end]
    assert 'return '+result in block
    declare='''
        key = ('''+args+''')
        cached = self.'''+cache+'''.get(key)
        if cached is not None:
            return cached
'''
    if limit:
        declare+='        if len(self.'+cache+') >= '+str(limit)+': self.'+cache+'.clear()\n'
    block=block.replace('        return '+result,'        self.'+cache+'[key] = '+result+'\n        return '+result)
    return s[:start]+declare+block+s[end:]


def make(out='duet24',prune=False):
    m=read('motion29')
    m=m[m.index('def bits('):]
    m=m.replace('        self.k = k','        self.k = k')
    m=m.replace('        self.shift = lru_cache(32768)(self._shift)','        self.shift_cache = {}')
    m=m.replace('        self.addr = lru_cache(16384)(self._addr)','        self.addr_cache = {}')
    m=m.replace('        self.find = lru_cache(32768)(self._find)','')
    m=m[:m.index('    def _find(')]+m[m.index('    def extract('):]
    m=m.replace('        return tuple((i, j.tolist())','        result = tuple((i, j.tolist())')
    m=m.replace('    def extract(', '        return result\n\n    def extract(')
    m=memoize(m,'_shift','shift_cache','i, mask','y',32000)
    m=memoize(m,'_addr','addr_cache','x, mask','result',8000)
    m=m.replace('def _shift(', 'def shift(').replace('def _addr(', 'def addr(')
    m=m.replace('        a = np.zeros((len(pairs), nf), dtype=np.uint64)','''        # R[i, x, t] is the peer pose mask after t movement ticks from
        # joint pose i, conditional on this actor ending at station pose x.
        # Reverse the actors to query the same table for the other cook.
        a = np.zeros((len(pairs), nf), dtype=np.uint64)''')
    m=m.replace('self.rev = rev =','self.rev =').replace('        self.pairs = pairs =','        pairs =')
    m=m.replace('        self.step = step =','        self.step = step =')
    m=m.replace('        assert P <= 64','')
    m=m.replace('        self.poses = tuple(poses)\n','')
    m=m.replace('        self.site =','        self.site =')
    n=read('events25')
    n=n[n.index('INV='):n.index('class Clock(')]
    a=read('events26')
    a=a[a.index('def market('):a.index('class Select(')]+a[a.index('def bias('):a.index('def build(')]
    s=read('events29')
    s=s[s.index('class Shift('):s.index('class Plan(')]
    if prune:
        z=read('events30')
        s=s[:s.index('    def edges(')]+z[z.index('    def edges('):z.index('class Plan(')]+s[s.index('    def reconstruct('):]
        s=s.replace('        self.mode=mode','        self.mode=mode\n        self.gap=4')
    s=s.replace('        self.after=lru_cache(32000)(self._after)','        self.after_cache={}')
    s=s.replace('        self.jobs=lru_cache(12000)(self._jobs)','        self.job_cache={}')
    s=memoize(s,'_after','after_cache','x,M,y,delay','out',64000)
    s=memoize(s,'_jobs','job_cache','a,b,v,w,s','act',12000)
    s=s.replace('def _after(','def after(').replace('def _jobs(','def jobs(')
    s=s.replace('        self.fmask=(1<<self.n)-1','''        # The low bits permit a second interaction in the same tick.
        # The high bits describe possible peer poses after its movement.
        self.fmask=(1<<self.n)-1''')
    s=s.replace('    def reconstruct(self,seq):','''    def reconstruct(self,seq):
        """Choose compatible motion endpoints backward along the chosen schedule."""''')
    s=s.replace('    def jobs(self,a,b,v,w,s):','''    def jobs(self,a,b,v,w,s):
        """A passed item adds ten to its code to forbid handing it back.
        The sign of the reservation s records which cook can retrieve it.
        """''')
    text='\n\n'.join(v.strip() for v in [header,m,n,a,s,read('solve_template'),read('table_template')])
    (root/(out+'.py')).write_text(text+'\n',encoding='utf-8',newline='\n')

if __name__=='__main__':
    make(sys.argv[1] if len(sys.argv)>1 else 'duet24',len(sys.argv)>2)

