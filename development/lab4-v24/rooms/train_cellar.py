"""Serial planner runs for public layout 9. All temporary output stays here."""
from pathlib import Path
import hashlib, time, sys, subprocess, tempfile, os, json
D=Path(__file__).resolve().parent
SPECS={
    # family, mask, perspective, budget, reweighting, horizon, price, discount, edge cost, extra noise, prior list.
    'truss': '4 2 0 1750000 0 105 10.6 .997 .47 .000 85179 rule.prior beam.prior rideA.prior close.prior banquet2.data:4',
    'grill': '4 5 0 1920000 1 105 11.18 .997 .46 .000 85197 rule.prior beam.prior chill.data:3',
    'cellar': '1 63 -1 1900000 2 99 8.75 .996 .43 .000 96291 distance.prior pose.prior beam.prior commute.data:3',
    'atrium': '0 63 -1 1800000 2 98 8.05 .996 .39 .000 97314 distance.prior pose.prior latent.data:3',
    'swift': '2 63 -1 1900000 2 94 7.64 .996 .44 .000 81465 direct.prior pose.prior express.data:3',
}
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def compile_exe(env):
    flags=['g++','-std=c++17','-O3','-march=haswell','-static','-ffast-math','-fno-strict-aliasing','cellar.cpp','-o','cellar.exe']
    subprocess.run(flags,cwd=D,env=env,check=True)
    return flags
def run(name,spec,flags,env):
    assert name.isalnum()
    args=spec.split()
    dep=['cellar.cpp','flow.h','../multi/repro/peer24.h','../multi/repro/motion20.h','../multi/repro/reaction.cpp','../multi/repro/search.cpp','../multi/fit2.text','../multi/fit2.bin']
    dep += [f.split(':')[0]for f in args[11:]]
    inp={k:sha(D/k)for k in dep}
    start=time.monotonic()
    cmd=['./cellar.exe','../multi/fit2',name,*args]
    print('start',cmd,flush=True)
    with (D/(name+'.fitlog')).open('w')as f:
        subprocess.run([str(D/'cellar.exe'),*cmd[1:]],cwd=D,env=env,check=True,stdout=f)
    sec=time.monotonic()-start
    out={name+k:sha(D/(name+k))for k in ('.data','.end')if (D/(name+k)).exists()}
    meta=dict(compiler=flags,cmd=cmd,inputs=inp,seconds=sec,outputs=out)
    (D/(name+'.fitjson')).write_text(json.dumps(meta,indent=1))
    print(name,round(sec,1),out,flush=True)
def main(names):
    env=os.environ.copy()
    env.update(TEMP=str(D/'tmp'),TMP=str(D/'tmp'))
    flags=compile_exe(env)
    for word in names:
        if '='in word:
            name,spec=word.split('=',1)
        else:
            name=word;spec=SPECS[name]
        run(name,spec,flags,env)
if __name__=='__main__':
    main(sys.argv[1:])
