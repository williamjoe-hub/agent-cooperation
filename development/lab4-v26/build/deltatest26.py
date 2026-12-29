"""Check primitive decisions against both implementations, independently for each policy."""
from lab25 import *
sys.path.insert(0,str(R/'variants/atlas/src'))
import parity25
from verifyroam26 import setup,world,terrain
if __name__=='__main__':
    n=sys.argv[1];epoch=int(sys.argv[2]);trials=int(sys.argv[3])
    parity25.public=lambda:{j:terrain(world(j))for j in range(16)}
    parity25.setup=setup
    for j in range(8):
        parity25.check('delta26',j,n,epoch,'delta26','Delta',trials=trials)
        (R/'logs'/f'parity_{n}_{epoch}.json').replace(R/'logs'/f'parity_{n}_{epoch}_{j}.json')

