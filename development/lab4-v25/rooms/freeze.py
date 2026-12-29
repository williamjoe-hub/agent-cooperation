"""Reproduce the previously tested rotor_3 integration in a separate folder."""
from pathlib import Path
import hashlib,json,re,shutil,ast
root=Path(__file__).resolve().parent
out=root/'release'/'agent'
out.mkdir(exist_ok=True,parents=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
a=hashlib.sha256('f048c3d69c3196b340e9fc383ff8e0b19967b047c8074b348ee1e7763a23b357'.encode())
scripts='rotor judgement signals dynamo polish forge alloy steam cascade voyage kiln'.split()
for p in [root/(k+'.py')for k in scripts]+[root/'fit'/'motion2.npz']:
    a.update(sha(p).encode())
assert a.hexdigest()==json.loads((root/'exactRotor'/'new-1-64-rotor_3.json').read_text())['version']
names={s:('rotor25' if s=='rotor' else 'room'+s+'25')for s in scripts}
for name in scripts:
    src=(root/(name+'.py')).read_text(encoding='utf8')
    if name=='rotor':
        src='"""Multiroom task allocation. Keep the previous action unless the in-episode classifier selects a different role."""\n'+src[src.index('from judgement'):src.index('DEPS=')]+src[src.index('def branch'):src.index('def policy')]+src[src.index('def action'):]
    if name=='kiln':
        src=src.replace('from hall import MAP,kitchen,initial\n','')
        src=src[:src.index('def plan(')]
    if name=='judgement':src=src.replace('Path(__file__).with_name("fit")/"motion2.npz"','Path(__file__).with_name("roommotion25.npz")')
    for key,value in names.items():
        src=src.replace('from '+key+' import ','from '+value+' import ')
    if name=='cascade':
        src=src.replace('import kiln,voyage','import roomkiln25 as kiln,roomvoyage25 as voyage')
    ast.parse(src)
    (out/(names[name]+'.py')).write_text(src,encoding='utf8')
shutil.copyfile(root/'fit'/'motion2.npz',out/'roommotion25.npz')
for p in sorted(out.glob('*.py')):
    for mod in ast.walk(ast.parse(p.read_text(encoding='utf8'))):
        if isinstance(mod,ast.ImportFrom):modules=[mod.module]
        elif isinstance(mod,ast.Import):modules=[v.name for v in mod.names]
        else:continue
        for name in modules:
            if name in ('pathlib','functools','numpy','collections'):continue
            assert (out/(name+'.py')).exists() or (root.parent/'base'/(name+'.py')).exists(),(p,name)
print(a.hexdigest(),sum(p.stat().st_size for p in out.iterdir()))

