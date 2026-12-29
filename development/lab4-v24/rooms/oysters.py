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
CONFIGS=((26,22,16,18),(34,28,18,24),(40,36,21,27),(42,33,21,18),
         (23,17,16,12),(46,31,22,14),(30,29,19,25),(37,27,20,23))
def train(i,cohort):
    assert 0<=i<len(CONFIGS)
    assert cohort=='oyster'
    name=f'{cohort}_{i}'
    folder=HERE/'stockroom'/name
    folder.mkdir(exist_ok=True,parents=True)
    fixed.D=adjust.D=folder
    fixed.N,fixed.EPOCHS,adjust.N,adjust.UPDATES=CONFIGS[i]
    a=568924459+i*443647
    b=611505617+i*1654393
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
