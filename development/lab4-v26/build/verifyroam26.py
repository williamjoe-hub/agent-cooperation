from lab25 import *
import parity25
from landmates26 import terrain,world
def setup(dll,j,x):
    o=parity25.initial(terrain(world(j)),17)
    k=parity25.kitchen(o);grid=np.ascontiguousarray(np.array(o['objects'],'i').ravel())
    assert dll.prepare24(1,k.w,len(grid),grid.ctypes.data,None,0)==2
    dll.setup25()
def main():
    parity25.public=lambda:{j:terrain(world(j))for j in range(16)}
    parity25.setup=setup
    for j in range(8):
        parity25.check('roam26',j,'strait',int(sys.argv[1]),'roam26','Roam',trials=4)
        (R/'logs'/f'parity_strait_{sys.argv[1]}.json').replace(R/'logs'/f'parity_roam{j}_{sys.argv[1]}.json')
if __name__=='__main__':main()
