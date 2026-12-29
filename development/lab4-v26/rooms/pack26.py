"""Freeze only the files of the shared-room controller. Test it with an isolated copy of Harbor."""
from b26 import *
import subprocess,shutil
HOOK='''        if self.surface24 == 9:
            import chamber26
            return chamber26.control(self, obs, Episode.prior25)'''
DEFAULT='''        if self.surface24 == 9:
            return self.prior25(obs)'''
def pack(args):
    assert not os.getenv('PACKED')
    home=W/args.path
    out=home/'agent'
    out.mkdir(parents=True,exist_ok=True)
    src=W/args.src
    first=src.read_text(encoding='utf8')
    code=first.replace("Path(__file__).parent/'fit'","Path(__file__).parent")
    assert code!=first and 'import os' not in code
    (out/'chamber26.py').write_text(code,encoding='utf8')
    code=['compass26','oven26','pan26','port26','ledger26']
    if args.traffic:code.append('traffic26')
    for name in code:shutil.copyfile(W/(name+'.py'),out/(name+'.py'))
    size=0
    for name in ['deli','pan','copper',*args.nets]:
        n=name+'26.npz'
        f=W/'fit'/n
        if not f.exists():
            epoch=dict(item.split('=')for item in args.snapshot)[name]
            f=W/'act'/name/('net'+epoch+'.npz')
        shutil.copyfile(f,out/n)
        with np.load(out/n,allow_pickle=False)as z:
            for k in z.files:
                v=z[k]
                assert v.dtype.kind in 'iufb' and np.isfinite(v).all()
                size+=v.nbytes
    assert size<(50<<20),size
    # Normalize source style in the release. Editors and lint tools are not runtime dependencies.
    env=os.environ.copy()
    env['RUFF_CACHE_DIR']=str(W/'temp')
    env['RAYON_NUM_THREADS']='1'
    if shutil.which('ruff'):
        subprocess.run(['ruff','check','--fix','--no-cache','--select','F821,F401,E9',str(out)],env=env,check=True)
        subprocess.run(['ruff','format','--no-cache','--line-length','94',str(out)],env=env,check=True)
    for f in out.glob('*.py'):
        compile(f.read_text(encoding='utf8'),str(f),'exec')
    site=W/'site'
    site.mkdir(exist_ok=True)
    files=sorted(out.iterdir())
    names=set(x.name for x in SRC.iterdir())
    assert not (names & set(x.name for x in files))
    for x in SRC.iterdir():
        assert x.is_file()
        if x.name=='submission.py':
            data=x.read_text(encoding='utf8')
            assert data.count(DEFAULT)==1
            (site/x.name).write_text(data.replace(DEFAULT,HOOK),encoding='utf8')
        elif not (site/x.name).exists():
            shutil.copyfile(x,site/x.name)
        assert x.name=='submission.py'or sha(site/x.name)==sha(x)
    for f in files:
        shutil.copyfile(f,site/f.name)
        assert sha(f)==sha(site/f.name)
    contents={f.name:{'bytes':f.stat().st_size,'sha256':sha(f)}for f in files}
    manifest=dict(source=sha(src),base=sha(SRC/'submission.py'),hook=HOOK,files=contents,
         archive_bytes=sum(info['bytes']for info in contents.values()),numpy_bytes=size,flags=vars(args))
    save(home/'manifest.json',manifest)
    print('installed',list(contents),manifest['archive_bytes'],size,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path');p.add_argument('--src',default='chamber26.py')
    p.add_argument('--traffic',action='store_true')
    p.add_argument('--nets',nargs='+',default=['granary','basilica','basil'])
    p.add_argument('--snapshot',nargs='*',default=[])
    args=p.parse_args();guard(4200)
    pack(args)

