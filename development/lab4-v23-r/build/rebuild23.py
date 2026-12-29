"""Recreate both ZIPs and check all SHA-256 digests from a clean unpacking."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import json,sys,subprocess,shutil
D=Path(__file__).resolve().parent
R=D.parent
def digest(p):
    h=sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def extract(p,root,expected):
    assert digest(p)==expected
    with ZipFile(p)as f:
        for name in f.namelist():
            assert (root/name).resolve().is_relative_to(root.resolve())
        f.extractall(root)
def launch(file):
    subprocess.run([sys.executable,'-B','-E',str(D/file)],cwd=R,check=True,stdout=subprocess.DEVNULL)
if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions are required.')
    old='0befbe4b376e6073a5853629b7a3f491ce15487a0852014cff90bee79ae04735'
    p=R/'dependencies.zip'
    if p.is_file():
        version=R/'v22'
        if not (version/'build/lab22.py').exists():extract(p,version,old)
        assert digest(p)==old
        extract(version/'base/oj.zip',version/'base','8ed72422115a70e4cf4840fcced5e4f3e1a96d015bc001c9f31565c075653ee7')
    extract(R/'base/oj.zip',R/'base','7f1e16c83c18fb7cf8b72f54643f553b903f90d07e4a3e605a6d497b2708f049')
    extract(R/'base/oj.zip',R/'src','7f1e16c83c18fb7cf8b72f54643f553b903f90d07e4a3e605a6d497b2708f049')
    launch('integrate23.py')
    assert digest(R/'oj.zip')=='79ff5e11ca8b6d91ea227385e622157a5395144614c9a85ed5955ee97246edc5'
    shutil.copyfile(R/'public-maps.json',R/'revised/public-maps.json')
    launch('refine23.py')
    value=digest(R/'revised/oj.zip')
    assert value=='7295d600d9dd9db2f7de9cb6fc57c68b045355a58ff258d2912b8ad5750f2c42'
    print('Verified V23-R',value)

