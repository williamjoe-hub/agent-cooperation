"""Build a self-contained candidate, leaving the previous freeze intact."""
from setup26 import *
import shutil,hashlib
def write(out,fil,body):
    raw=body.encode() if isinstance(body,str)else body
    (out/fil).write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest(),fil)
def prepare(src,destination,early):
    out=WORK/destination;out.mkdir(exist_ok=True)
    root=WORK/src
    for p in root.iterdir():
        if p.is_file()and not p.name=='anchor26.py':
            write(out,p.name,p.read_bytes())
    s=(root/'anchor26.py').read_text(encoding='utf-8')
    path=WORK/early
    add=path.read_text(encoding='utf-8')
    a=add.index('@lru_cache(16)')
    b=add.index('class Team(')
    aux=add[a:b]
    aux=aux.replace("proposals(k)['pair_oos']","proposals(k, choices(k))['pair_oos']")
    py="""        if mode == 'pair':
            result['pair_oos'] = sites(split + s)
        if mode == 'buffer':
"""
    s=s.replace("        if mode == 'buffer':\n",py)
    a=s.index('class Team(')
    c=s.index('        if t < 35',a)
    z=add[b:].rstrip().split('        return action\n')[:-1]
    top=add[b:].rstrip()
    assert top.endswith("        return action")
    top=top[:-len("        return action")]
    top=top.replace("        if not (3 <= t <= 12) or not getattr(self, 'future', None):", "        if not getattr(self, 'future', None):")
    part=top.index("        graph = first_graph")
    top=top[:part]+"        if 3 <= t <= 12:\n"+'\n'.join('    '+line for line in top[part:].splitlines())+'\n'
    s=s[:a]+aux+top+s[c:]
    write(out,"selfanchor26.py",s)
    return out
def check_package(root,dest):
    path=WORK/dest;path.mkdir(exist_ok=True)
    for src in BASE.iterdir():
        if not src.is_file()or src.name=='oj.zip':continue
        p=path/src.name
        if (root/src.name).is_file():continue
        if src.name=='submission.py':
            body=src.read_bytes().replace(b'from slope25 import Team',b'from selfanchor26 import Team')
            assert body.count(b'from selfanchor26 import Team')==1
            p.write_bytes(body)
        elif not p.is_file():
            shutil.copyfile(src,p)
        else:
            assert p.read_bytes()==src.read_bytes()
    for f in root.iterdir():
        if f.is_file():shutil.copyfile(f,path/f.name)
if __name__=='__main__':
    source,dest,mode,*extra=sys.argv[1:]
    out=prepare(source,dest,mode+'.py')
    if extra:check_package(out,extra[0])

