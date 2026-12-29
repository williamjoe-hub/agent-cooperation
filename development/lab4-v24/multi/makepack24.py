"""Prepare a standalone training snapshot for the sparse corridor responses."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import shutil,sys,hashlib,json
import numpy as np
D=Path(__file__).resolve().parent
W=D.parents[1]
Q=D/'repro'
Q.mkdir(exist_ok=True)
V=W/'lab4-v22'/'build'
S=W/'lab4-v7'/'v6'/'src'
def prepare():
    inputs={}
    for p in (D/'peer24.h',D/'end24.h',V/'dense19.h',V/'motion20.h',S/'reaction.cpp',S/'search.cpp',D/'bundle24.py',D/'novel-manifest.json'):
        shutil.copyfile(p,Q/p.name)
    code=(D/'adaptive.cpp').read_text(encoding='utf8')
    code=code.replace('readpg(prefix+".pg");','assert(kind==0||kind==2);')
    code=code.replace('string dir="../../lab4-v22/build/train/";','string dir="";')
    (Q/'generator.cpp').write_text(code,encoding='utf8')
    with ZipFile(Q/'inputs.zip','w',compression=ZIP_DEFLATED,compresslevel=6)as f:
        def put(label,data):
            f.writestr(label,data)
            inputs[label]=[len(data),hashlib.sha256(data).hexdigest()]
        for name in ('fit2.text','fit2.bin'):
            put(name,(D/name).read_bytes())
        for stem in ('macro9_1','motion9_3','actor9_2','cool9_0'):
            name=stem+'.demo'
            put(name,(V/'train'/name).read_bytes())
        for stem in ('macro9_1','motion9_3'):
            name=stem+'.data'
            a=np.fromfile(V/'train'/name,'u8,u4,u4')
            keep=(a['f0']<(1<<57)) & (a['f2']>=3)
            put(name,a[keep].tobytes())
    (Q/'inputs.json').write_text(json.dumps(inputs,indent=1))
    print('input archive', (Q/'inputs.zip').stat().st_size)
if __name__=='__main__':prepare()
