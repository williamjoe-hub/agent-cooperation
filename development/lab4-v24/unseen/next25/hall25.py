"""Independent conditional set for stove faces reachable from different sides of a cut."""
if __name__=='__main__':
    import resource25
    resource25.wait()
import rare25
from division25 import sides
from paired25 import core,initial,D
from arena.maps import generate
from supply25 import aisle

def seed(n,u):return 51000229+397*n+499973*u
def source(n,u):
    assert u in (0,1) and 0<=n<128
    return generate(('bottleneck','multiroom')[u],seed(n,u))
def geometry(m):
    k=core.kitchen(initial(m,0))
    roles=sides(k)
    rare=aisle(k)
    if not roles or rare and not rare[-2]:return (),False
    return [m['family']],True
if __name__=='__main__':
    rare25.seed=seed
    rare25.source=source
    rare25.geometry=geometry
    rare25.D=D/'stoves'
    rare25.D.mkdir(exist_ok=True)
    rare25.main()
