from bench import *
import freight24,work13
def show(j):
    d=map_for(j)
    k=core.kitchen(initial(d,0))
    grid=freight24.layout(k)
    print(j,d['family'],work13.area(k),grid.mean,k.onions,k.plates,k.pots,k.goals,grid.passable)
    print('\n'.join(d['grid']))
if __name__=='__main__':
    for j in ranges(sys.argv[1]):show(j)

