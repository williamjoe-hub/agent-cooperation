"""Build isolated stress partners unrelated to the submitted policy."""
import guard
guard.pause()
from bench import *
import offline24,fixed,adjust
ROOT=D/'actors'
ROOT.mkdir(exist_ok=True)
fixed.D=adjust.D=offline24.D=ROOT
before=dynamics.initial
def init(spec,s):
    if not s:s=21000263
    assert 21000000<=s<=21999999
    return before(spec,s)
fixed.N=26
fixed.W=68
fixed.EPOCHS=22
adjust.N=12
adjust.UPDATES=9
def fit(j):
    assert 200<=j<230
    if j%5==3:return
    spec=map_for(j)
    spec.setdefault('id',f'generated-{j}')
    a=21311333+1301*j
    b=21627017+839*j
    print('actor',j,a,b,flush=True)
    dynamics.initial=init
    try:
        if not (ROOT/f'map{j}.json').exists():
            fixed.train(j,a-572634-j*787,spec)
        purge();guard.check();guard.pause()
        if not (ROOT/f'rl{j}.json').exists():
            adjust.fit(j,b-8939944-j*311,spec)
    finally:dynamics.initial=before
    print('trained',j,guard.mem(),flush=True)
if __name__=='__main__':
    for j in ranges(sys.argv[1]):
        guard.pause()
        fit(j)
        purge()
