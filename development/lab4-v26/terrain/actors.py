"""Fit independent per-map BC and shared actor-only PPO teammates."""
import guard
guard.pause()
from bench import *
import offline24,fixed,adjust
ROOT=D/'actors'
ROOT.mkdir(exist_ok=True)
fixed.D=adjust.D=offline24.D=ROOT
before=dynamics.initial
def init(spec,s):
    if not s:s=28000263
    assert 28000000<=s<=28999999, s
    return before(spec,s)
fixed.N=24
fixed.W=68
fixed.EPOCHS=21
adjust.N=12
adjust.UPDATES=9
def fit(j,rl=True):
    spec=map_for(j)
    spec.setdefault('id',f'generated-{j}')
    a=28311333+1301*j
    b=28627017+839*j
    print('actor',j,a,b,flush=True)
    dynamics.initial=init
    try:
        if not (ROOT/f'map{j}.json').exists():
            fixed.train(j,a-572634-j*787,spec)
        purge();guard.check();guard.pause()
        if rl and not (ROOT/f'rl{j}.json').exists():
            adjust.fit(j,b-8939944-j*311,spec)
    finally:dynamics.initial=before
    print('trained',j,guard.mem(),flush=True)
if __name__=='__main__':
    for j in ranges(sys.argv[1]):
        guard.pause()
        fit(j,len(sys.argv)<3 or sys.argv[2]=='rl')
        purge()
