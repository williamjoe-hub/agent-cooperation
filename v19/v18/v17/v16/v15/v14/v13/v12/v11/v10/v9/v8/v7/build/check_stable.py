"""Recreate the conservative ZIP in an empty project and test two changed layouts."""
from pathlib import Path
import sys,subprocess,json,shutil
from tempfile import TemporaryDirectory
from polish7 import train, R, S, D, ev, read_json
def main():
    locked=read_json(D/'selection.json')
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/'src').mkdir()
        for name in ('arena','manifest.txt','freeze.py','policy_lib.py'):
            p=S/name
            if p.is_dir():shutil.copytree(p,root/'src'/name)
            else:shutil.copyfile(p,root/'src'/name)
        old=(S/'verify.py').read_text(encoding='utf-8-sig')
        text=old.replace('MAPS = ("cramped_room", "known-handoff")','MAPS = ("forced_coord", "known-multiroom")')
        assert text!=old
        (root/'src/verify.py').write_text(text,encoding='utf8')
        shutil.copyfile(R/'public-maps.json',root/'public-maps.json')
        # Protect the tested archive by rebuilding into a private folder.
        import polish7
        polish7.D=root/'output'
        new=train(root/'src')
        assert locked==json.loads(json.dumps(new)) and ev.sha(D/'oj.zip')==new['archive']
        subprocess.run([sys.executable,'-E','-B',str(root/'src/verify.py'),'--zip',str(D/'oj.zip'),'--output',str(D/'verify.json')],check=True)
if __name__=='__main__':main()


