"""Record the exact frozen delta and the checks performed against the V25 package."""
from setup26 import *
import hashlib
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def verify():
    expected=check()
    root=WORK/'release26b';test=WORK/'checkb'
    hashes={p.name:digest(p)for p in sorted(root.iterdir())if p.is_file()}
    assert len(hashes)==7
    for name,v in hashes.items():assert digest(test/name)==v
    for f in BASE.iterdir():
        if not f.is_file()or f.name in hashes or f.name in ('oj.zip','submission.py'):continue
        assert f.read_bytes()==(test/f.name).read_bytes()
    src=(BASE/'submission.py').read_bytes()
    assert (test/'submission.py').read_bytes()==src.replace(b'from slope25 import Team',b'from selfanchor26 import Team')
    public=json.loads((WORK/'publishable-public.json').read_text())
    assert public['digest']==hashes['shortcuts24.npz']
    with np.load(root/'shortcuts24.npz',allow_pickle=False)as shelves:
        assert all(shelves[k].dtype.kind in 'iu' for k in shelves.files)
    out=dict(base=expected,files=hashes,hook=dict(filename='submission.py',old='from slope25 import Team',new='from selfanchor26 import Team'),tested_package='checkb',public=public)
    for key in ('independence26','bridge-invariance','fresh26-paired','hotfinal-paired','multifinal-paired','grids26','ablation-all26','chain26','rerun26','isolated26'):
        path=WORK/(key+'.json')
        if path.is_file():out[key]=dict(file=path.name,digest=digest(path))
    (WORK/'release26b-manifest.json').write_text(json.dumps(out,indent=1))
    print('manifest',expected,len(hashes),list(out))
if __name__=='__main__':verify()




