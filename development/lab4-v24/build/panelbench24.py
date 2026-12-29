"""Out-of-cohort development games. These are available for selection, never labeled final."""
from arena24 import *
def deck(m):
    return {'rule':['balanced','delivery','patient'],
       'bc':['delta','kiwi','bronze','tide','mint','glow','lagoon','lime','quartz'],
       'pg':['pg24_1','pg24_2']}
def classes(n):
    if n in ('balanced','delivery','patient'):return 7
    if n.startswith('pg'):return 6
    if n in ('delta','tide','lagoon'):return 3
    if n in ('kiwi','mint','lime'):return 4
    return 5
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('maps',nargs='+',type=int);p.add_argument('--n',type=int,default=8);p.add_argument('--workers',type=int,default=1)
    p.add_argument('--subset',nargs='*');p.add_argument('--prefix',default='outside')
    c=p.parse_args()
    assert freeze(R/'base')==ANCHOR
    todo=[(m,c.n,61880264,g,name,c.prefix) for m in c.maps for g,peers in deck(m).items() if not c.subset or g in c.subset for name in peers]
    if c.workers<=1:list(map(run,todo))
    else:
        with ProcessPoolExecutor(c.workers)as pool:list(pool.map(run,todo))


