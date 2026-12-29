"""V27 uses immutable local data from V26. All new runs are created under this version."""
from pathlib import Path
import sys
D27=Path(__file__).resolve().parent
ROOT=D27.parent
PREV=ROOT.parent/'lab4-v26'
S26=PREV/'src'
sys.path.insert(0,str(PREV/'build'))
from lab25 import *
sys.path[:0]=[str(D27),str(S26)]
ANCHOR27='0c7b24fe146fa8f5b05a45e80ce4d81e6724484be0872dc43a0ba9214b75732d'
def folder(tag):
    return S26 if tag=='base' else ROOT/'src' if tag=='src' else ROOT/'variants'/tag/'src'
def packed(tag):return folder(tag).parent/'oj.zip'
def anchor():
    assert sha(packed('base'))==ANCHOR27
    return ANCHOR27
def record(tag):return read(folder(tag).parent/'package.json')
if __name__=='__main__':
    import shutil
    print(anchor(),available(),flush=True)
    for path in ('public-maps.json','environment.yml'):
        if not(ROOT/path).exists():shutil.copyfile(PREV/path,ROOT/path)
    for name in ('harbor','opal','cedar','saffron'):
        src=PREV/'logs'/(name+'-locked.json')
        out=ROOT/'logs'/src.name
        if not out.exists():shutil.copyfile(src,out)
        assert sha(out)==sha(src)
    save(ROOT/'logs/baseline.json',dict(version='V26 Summit',sha256=ANCHOR27,reported=[12.710,15.104,11.483,12.157],
         note='Associated by submission time and default package. No OJ upload by this project.'))

