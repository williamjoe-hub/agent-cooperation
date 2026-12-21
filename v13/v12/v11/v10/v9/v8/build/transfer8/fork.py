from pathlib import Path
p=Path(__file__).resolve().parent
f=(p.parents[1]/'base/swarmteam.py').read_text()
s=f[f.index('@lru_cache(128)'):f.index('def utility')]
s='''from functools import lru_cache
from operator import itemgetter
from swarmteam import contacts,walk,utility
'''+s.replace('relay(k, feed, option)','relay(k, feed, variant)').replace('hand(k, state, option)','hand(k, state, variant)').replace('    source = k.onions[0]','''    alpha,beta,gamma,tie,limit=variant
    source = k.onions[0]''').replace('+ 0.24 * (placed + end)','+ alpha * max(placed,end-14)').replace('+ 0.075 * (max(0, i - end) + max(0, j - end))','+ beta * (max(0, i - end) + max(0, j - end))').replace('- 4.5 * d','- gamma * d').replace('min(j, 3), b)','min(j, 3), b, (end-placed)//tie if tie else 0)').replace('[:95]','[:limit]').replace('            for bowl','            for bowl')
s+='''
def solve(k,state,h,opt):
    if not k.bridge:return ()
    variants=[(0.85,.27,1,5,98),(.57,.53,0,7,110),(0.27,.18,0,0,91)]
    return max([hand(k,state,v) for v in variants],key=lambda path:utility(k,state,path))
'''
(p/'relay8.py').write_text(s)
