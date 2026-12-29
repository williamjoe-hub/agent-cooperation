"""Keep the earlier losses for comparison. Link final results only when the hashes match."""
from lab19 import *
import shutil,subprocess
def copy(a,b):shutil.copyfile(a,b)
def run(name,*args):
    subprocess.run([sys.executable,'-E','-B','build/'+name+'.py',*args],cwd=R,check=True)
if __name__=='__main__':
    L=R/'logs';B=R/'revised';A=D/'ablation'/'third'
    sig=freeze(B/'src')
    assert read(B/'logs/integration.json')['archive']==sig
    if freeze(R/'src')!=sig:
        for f in ['integration','summary','src-fresh','src-mix','verify','recheck','cold19','pinned-fresh','rooms-src','rooms']:
            p=L/(f+'.json')
            if p.exists():copy(p,A/p.name)
        for f in ('summary','replications','external','blind','reserve','v19','trial-v19','outside-v19','blind-v19','reserve-v19','final-v19','locked-v19'):
            p=D/'validation'/(f+'.json');copy(p,A/('pg-'+p.name))
        run('integrate19')
        assert sig==freeze(R/'src')
    for tag in ('fresh','mix'):
        p=L/f'revised-{tag}.json'
        if p.exists():
            assert read(p)['archive']==sig
            copy(p,L/f'src-{tag}.json')
    for p in (B/'logs').glob('*.json'):
        if p.stem=='integration':continue
        a=read(p)
        assert a.get('archive_sha256',a.get('archive'))==sig
        copy(p,((D/'validation')if p.stem.endswith('v19')else L)/p.name)
    if 'all' in sys.argv:
        for m in ('checkpg','repeat','other','blind','reserve','final','locked','lastrooms','hold','outside','rooms'):run(m+'19','stats')
        run('scores19')
        run('contrast19')
        run('replays19')



