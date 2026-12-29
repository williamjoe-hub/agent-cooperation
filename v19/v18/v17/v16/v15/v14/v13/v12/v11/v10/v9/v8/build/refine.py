"""Apply the two release adjustments to the locked first V8 archive."""
from lab8 import *
import subprocess,shutil
def main():
    root=R/'refined'
    S=root/'src'
    S.mkdir(parents=True,exist_ok=True)
    assert freeze(R/'src')==read(R/'logs/integration.json')['archive']
    with zipfile.ZipFile(R/'oj.zip') as z:z.extractall(S)
    for name in ['freeze.py','manifest.txt','policy_lib.py','verify.py']:shutil.copyfile(R/'src'/name,S/name)
    shutil.copytree(R/'src/arena',S/'arena',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(R/'public-maps.json',root/'public-maps.json')
    for name in ['fixpass/passage8.py','relayfix/relay_fixed.py']:
        f=D/name
        shutil.copyfile(f,S/("relay_handoff.py" if name.startswith("relayfix/") else f.name))
    cmd=subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],check=True,capture_output=True,text=True)
    (R/'logs/final-manifest.txt').write_text(cmd.stdout)
    from final_eval import changes
    changed=changes(root)
    assert set(changed)=={'passage8.py','relay_handoff.py'}
    sig=sha(root/'oj.zip')
    save(R/'logs/release.json',dict(archive=sig,original=sha(R/'oj.zip'),files={n:sha(S/n) for n in changed}))
    verify=S/'verify.py'
    t=verify.read_text(encoding='utf-8-sig')
    assert 'MAPS = ("cramped_room", "known-handoff")' in t
    t=t.replace('MAPS = ("cramped_room", "known-handoff")','MAPS = ("forced_coord", "known-bottleneck", "known-handoff")')
    verify.write_text(t,encoding='utf8')
    print(sig,(root/'oj.zip').stat().st_size)
if __name__=='__main__':main()
