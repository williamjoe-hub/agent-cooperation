"""Create new warm-start learned partners using independently generated heuristic traces and PPO."""
from hall import *
import contextlib,probe,fixed,adjust
probe.TAGS={9:SRC}
probe.R=R
PARAMS=((32,21,19,13,72),(39,27,21,18,80),(44,31,22,22,96),(28,24,17,10,80),
        (35,30,19,16,64),(41,35,24,26,80),(36,24,22,14,80),(29,21,18,18,96),
        (42,33,21,19,80),(38,27,19,16,72))
def train(cohort,i):
    assert 0<=i<len(PARAMS) and cohort in ('aurora','haven')
    name=f'{cohort}_{i}'
    folder=D/'stockroom'/name
    folder.mkdir(exist_ok=True,parents=True)
    fixed.D=adjust.D=folder
    fixed.N,fixed.EPOCHS,adjust.N,adjust.UPDATES,fixed.W=PARAMS[i]
    a=(432137691 if cohort=='aurora' else 479070653)+i*723953
    b=(548103989 if cohort=='aurora' else 590230769)+i*1221011
    if not (folder/'rl9.json').exists():
        guard(3200)
        with (folder/'training.txt').open('w',encoding='utf8') as log,contextlib.redirect_stdout(log):
            fixed.train(9,a)
            adjust.fit(9,b)
    x=read(folder/'map9.json');y=read(folder/'rl9.json')
    assert (x['n'],x['epochs'],y['n'],y['updates'])==PARAMS[i][:4]
    assert sha(folder/'map9.npz')==x['archive']==y['init']
    assert sha(folder/'rl9.npz')==y['archive']
    item=dict(name=name,teacher_offset=a,warm_offset=b,recipe=PARAMS[i],
              teacher=x['archive'],weights=y['archive'],source=sha(__file__),
              fixed=sha(fixed.__file__),adjust=sha(adjust.__file__),anchor=ANCHOR)
    save(folder/'provenance.json',item)
    print(name,y['archive'],round(x['seconds']+y['seconds'],1),mem(),flush=True)
if __name__=='__main__':
    verify()
    for arg in sys.argv[2:]:train(sys.argv[1],int(arg))
