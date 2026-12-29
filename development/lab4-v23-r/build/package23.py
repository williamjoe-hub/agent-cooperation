from pathlib import Path
import sys,shutil,tempfile,subprocess
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
from rebuild23 import R,D,digest
F=R/'revised'
out=R.parent/'lab4-v23-r'
def include(p):
    rel=p.relative_to(R)
    if len(rel.parts)==1:
        return p.suffix in {'.yml','.txt','.html','.md','.js','.json'}
    if 'cache' in rel.parts or '__pycache__' in rel.parts or 'tmp' in rel.parts:return False
    unit=rel.parts[0]
    if unit=='base':return rel.as_posix()=='base/oj.zip'
    if unit=='src':return p.suffix in {'.py','.txt'}
    if unit=='revised':return rel.parts[1]=='logs' and p.suffix=='.json'
    if unit not in ('pg','relay','room','logs','build'):return False
    if p.suffix=='.data':return p.name in ('long1_0.data','long6_0.data')
    if p.name in ('starts23.json','frames-base.json','frames-src.json'):return False
    return p.suffix in ('.json','.py','.js','.md','.cpp','.h','.npz')
def bundle(target):
    with ZipFile(target,'w',compression=ZIP_DEFLATED,compresslevel=3)as archive:
        archive.write(R.parent/'lab4-v22/reproduction.zip','dependencies.zip',compress_type=ZIP_STORED)
        for p in sorted(R.rglob('*')):
            if not p.is_file()or not include(p):continue
            archive.write(p,p.relative_to(R))
    print('bundle',target.stat().st_size,flush=True)
def check(target):
    with tempfile.TemporaryDirectory(dir=R.parent/'tmp')as d:
        dest=Path(d)
        with ZipFile(target)as z:z.extractall(dest)
        for args in [('build/rebuild23.py',),('build/scores23.py','--stage'),('build/checkconfirm23.py',)]:
            if args[0].endswith('checkconfirm23.py') and not (dest/'logs/v19-confirm.json').exists():continue
            subprocess.run([sys.executable,'-B','-E',*args],check=True,cwd=dest)
        assert digest(dest/'revised/oj.zip')==digest(F/'oj.zip')
        print('Clean rebuild passed.',flush=True)
if __name__=='__main__':
    out.mkdir(exist_ok=True)
    path=out/'reproduction.zip'
    if 'checkonly' not in sys.argv:bundle(path)
    check(path)

