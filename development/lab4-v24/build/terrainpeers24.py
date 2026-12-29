"""Create fresh 26-channel test partners for the generated maps in the mixed PG suites."""
from design24 import *
import argparse, probe as ph, fixed, adjust
ph.TAGS={9:R/'base'}
ph.R=R
def job(arg):
    m,g=arg
    suite={9:'flight',10:'mirror'}[g]
    fixed.maps=adjust.maps=lambda:maps24(suite)
    assert fixed.maps()[m]['family']!='handoff'
    dest=pgroot(f'24_{g}');dest.mkdir(exist_ok=True,parents=True)
    fixed.D=adjust.D=dest
    fixed.N,fixed.EPOCHS,adjust.N,adjust.UPDATES={9:(41,29,18,17),10:(32,23,20,13)}[g]
    a=dest/f'map{m}.npz'
    b=dest/f'rl{m}.npz'
    if not a.is_file():fixed.train(m,19320488+g*35011)
    if not b.is_file():adjust.fit(m,52358943+g*4906)
    r=read(b.with_suffix('.json'))
    assert r['archive']==sha(b) and r['init']==sha(a)
    return dict(map=m,layout=maps24(suite)[m]['id'],trial=g,suite=suite,script=sha(__file__),weights=r['archive'],init=r['init'],updates=r['updates'])
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('--jobs',type=int,default=1)
    args=q.parse_args()
    todo=[(m,g)for g in (9,10)for m in range(10,20)if maps24('flight')[m]['family']!='handoff']
    if args.jobs<=1:rows=list(map(job,todo))
    else:
        with ProcessPoolExecutor(args.jobs)as pool:rows=list(pool.map(job,todo))
    save(D/'validation/panel-new.json',rows)
    print(len(rows),'complete')

