"""Re-evaluate only public boards for which the V9-R policy differs."""
from lab9 import *
from tempfile import TemporaryDirectory
import multiprocessing as mp,subprocess
P=R/'revised'
def task(arg):
    dest,suite,j,sig=arg
    if suite=='extra':
        sys.path.insert(1,str(D/'extra9'))
        from extra9 import run9 as runner
        m=read(D/'extra9/design.json')['maps'][j]
    else:
        import run9 as runner
        m=read(D/'design.json')['maps'][j]
    return suite,runner.one((dest,suite,j,m,sig))
def main():
    sig=freeze(P/'src')
    release=read(P/'release.json')
    assert sig==release['archive'] and release['original']==freeze(R/'src')
    src=P/'src'
    sys.path.insert(0,str(src))
    from core import kitchen
    from dynamics import initial
    import cache9
    boards=public()
    assert [i for i,m in enumerate(boards) if len(kitchen(initial(m,0)).pots)==1 or cache9.applies(kitchen(initial(m,0)))]==release['ids']
    parent=read(R/'logs/integration.json')['files']
    assert {k for k,v in release['files'].items() if parent.get(k)!=v}=={'responder.py','cache9.py'}
    jobs=[]
    with TemporaryDirectory() as p:
        dest=Path(p).resolve()
        with zipfile.ZipFile(P/'oj.zip')as z:z.extractall(p)
        jobs=[(dest,suite,i,sig) for i in release['ids'] for suite in ['extra','prior','blind']]
        with mp.get_context('spawn').Pool(6,maxtasksperchild=1)as pool:
            data=[]
            for suite,x in pool.imap_unordered(task,jobs):
                print(suite,x['idx'],round(x['seconds'],1),flush=True)
                data.append(dict(suite=suite,result=x))
    save(P/'checks.json',dict(script=sha(Path(__file__)),archive=sig,checks=data))
if __name__=='__main__':main()
