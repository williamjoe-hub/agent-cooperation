"""Drive the actual compact inference module against independent local partners."""
from pathlib import Path
import sys
from functools import lru_cache
D=Path(__file__).resolve().parent
B=D.parent/'build'
sys.path.insert(1,str(B))
import sense24
import backdoor24
from dynamics import encode
@lru_cache(4)
def books(m):return backdoor24.load(D/({1:'candidate',2:'novel',3:'alt',4:'strong'}[m]+'.npz'))
@lru_cache(2)
def sense():return sense24.load(B/'sense24.npz')
def choose(e,o,old):
    mode=type(e).mode
    if not hasattr(e,'sense24'):e.sense24=sense24.Style(sense())
    e.sense24.update(e.k,encode(e.k,o),e.role)
    u=backdoor24.choose(e,o,old,books(mode),e.sense24.prob)
    return e.sense24.sent(u)



