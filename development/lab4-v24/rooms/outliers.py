"""Prepare new m9 warm-start self-play partners in a local evaluation directory."""
from pathlib import Path
import contextlib, sys, json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'build'))
from lab24 import freeze, ANCHOR, sha, read, save
import probe, fixed, adjust
probe.TAGS={9:HERE.parent/'base'}
probe.R=HERE.parent

# Teacher trajectories, epochs, self-play trajectories, update count.
CONFIGS=((27,21,16,11),(38,27,20,14),(46,34,22,30),
         (31,22,18,13),(36,29,21,19),(43,32,23,24),
         (25,19,17,15),(38,28,20,11),(35,22,22,17),(34,33,20,26))
def train(i,cohort):
    assert 0<=i<len(CONFIGS)
    assert cohort in ('mosaic','harbor')
    assert i<8 or cohort=='harbor'
    name=f'{cohort}_{i}'
    folder=HERE/'stockroom'/name
    folder.mkdir(exist_ok=True,parents=True)
    fixed.D=adjust.D=folder
    fixed.N,fixed.EPOCHS,adjust.N,adjust.UPDATES=CONFIGS[i]
    a=(133642951 if cohort=='mosaic' else 319731917)+i*717911
    b=(211715159 if cohort=='mosaic' else 427579813)+i*1290977
    if not (folder/'rl9.json').exists():
        with (folder/'training.txt').open('w',encoding='utf8') as log,contextlib.redirect_stdout(log):
            fixed.train(9,a)
            adjust.fit(9,b)
    x=read(folder/'map9.json');y=read(folder/'rl9.json')
    assert (x['n'],x['epochs'],y['n'],y['updates'])==CONFIGS[i]
    assert sha(folder/'map9.npz')==x['archive']==y['init']
    assert sha(folder/'rl9.npz')==y['archive']
    item=dict(name=name,teacher_offset=a,warm_offset=b,recipe=CONFIGS[i],
              teacher=x['archive'],weights=y['archive'],source=sha(__file__),
              fixed=sha(fixed.__file__),adjust=sha(adjust.__file__),anchor=ANCHOR)
    save(folder/'provenance.json',item)
    print(name,y['archive'],round(x['seconds']+y['seconds'],1),flush=True)
if __name__=='__main__':
    assert freeze(HERE.parent/'base')==ANCHOR
    for arg in sys.argv[2:]:
        train(int(arg),sys.argv[1])
