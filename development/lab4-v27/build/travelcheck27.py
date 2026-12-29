from traverse27 import *
import parity27 as p
def evaluate(name,epoch,js,n):
    p.public=lambda:{j:terrain(world(j))for j in js}
    p.setup=lambda dll,j,peers:enable(dll,config(terrain(world(j))))
    for j in js:
        p.check('transit27',j,name,epoch,'transit27','Transit',trials=n)
        (ROOT/'logs'/f'parity_{name}_{epoch}.json').replace(ROOT/'logs'/f'parity_{name}_{epoch}_world{j}.json')
if __name__=='__main__':evaluate(sys.argv[1],int(sys.argv[2]),list(map(int,sys.argv[4:])),int(sys.argv[3]))
