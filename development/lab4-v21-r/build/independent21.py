"""Post-freeze learned partners on new layouts. Evaluate the two archives in separate workers."""
from spare21 import *
import hold21
hold21.peer=peer
def panel_jobs(tag):
    return [(m,n,8216387+j*91+k*10194,4,tag)for k,n in enumerate(NAMES)for j,m in enumerate(layouts())]
def record(tag):
    fp=freeze(R/tag)
    with ProcessPoolExecutor(5) as pool:rows=list(pool.map(hold21.one,panel_jobs(tag)))
    assert fp==freeze(R/tag)
    save(R/'logs'/('extra-'+tag+'.json'),dict(archive=fp,partners=[sha(D/(p+'.npz'))for p in NAMES],script=sha(Path(__file__)),driver=sha(D/'hold21.py'),teacher=sha(D/'spare21.py'),maps=layouts(),rows=rows))
def score_extra():
    groups={}
    for tag in ('base','src'):
        a=read(R/'logs'/('extra-'+tag+'.json'))
        assert a['archive']==freeze(R/tag) and a['maps']==layouts()
        assert a['partners']==[sha(D/(p+'.npz'))for p in NAMES]
        assert a['script']==sha(Path(__file__)) and a['driver']==sha(D/'hold21.py') and a['teacher']==sha(D/'spare21.py')
        for row,(m,p,s,n,_) in zip(a['rows'],panel_jobs(tag),strict=True):
            assert (row['map'],row['family'],row['peer'],row['seed'])==(m['id'],m['family'],p,s)
        groups[tag]=a['rows']
    x=np.array([[r['counts'] for r in g]for g in groups.values()]).reshape(2,3,20,2,4)
    out={}
    for i,split in enumerate(('public','new')):
        a=x[:,:,i*10:(i+1)*10]
        d=a[1]-a[0]
        fam={f:np.flatnonzero(np.array([m['family']for m in layouts()[i*10:(i+1)*10]])==f) for f in FAMILIES}
        score=np.mean([a[:,:,ids].mean((1,2,3,4))for ids in fam.values()],0)
        out[split]=dict(n=d.size,score=score.tolist(),delta=float(score[1]-score[0]),orders=a.sum((1,2,3,4)).tolist(),partner=d.sum((1,2,3)).tolist(),maps=d.sum((0,2,3)).tolist(),family={f:int(d[:,ids].sum())for f,ids in fam.items()},wins=int((d>0).sum()),losses=int((d<0).sum()),zeros=(a==0).sum((1,2,3,4)).tolist())
    save(R/'logs/extra.json',out)
    print(out)
if __name__=='__main__':
    if 'train' in sys.argv:
        with ProcessPoolExecutor(3)as pool:print(list(pool.map(train,range(3))),flush=True)
    if 'stats' not in sys.argv:
        for tag in ('base','src'):record(tag)
    score_extra()

