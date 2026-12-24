"""Re-evaluate the amended archive from scratch against the same frozen partners."""
from checkpg19 import *
import locked19,final19,repeat19,other19,blind19,reserve19
import lastrooms19,hold19,outside19,rooms19
B=R/'revised'
def replay_one(job):
    module,row=job
    ph.TAGS[19]=B/'src'
    if not module:return ph.run((19,row['idx'],row['peer'],row['n'],row['seed']))
    return globals()[module].test((19,row['idx'],row['trial']))
def rerun_pg(n):
    sig=freeze(B/'src')
    with ProcessPoolExecutor(n)as pool:
        for key,s in [('',''),('trial-','repeat19'),('outside-','other19'),('blind-','blind19'),('reserve-','reserve19'),('final-','final19'),('locked-','locked19')]:
            old=read(OUT/(key+'v18.json'))
            assert old['archive']==freeze(R/'base')
            field='rows' if s else 'raw'
            jobs=[(s,row)for row in old[field]]
            y=list(pool.map(replay_one,jobs))
            assert sig==freeze(B/'src')
            save(B/'logs'/(key+'v19.json'),{**old,field:y,'archive':sig,'driver':sha(Path(__file__))})
def unseen(n):
    sig=freeze(B/'src')
    with ProcessPoolExecutor(n)as pool:
        for f in ['rooms','hold','outside','lastrooms']:
            x=read(R/'logs'/(f+'-base.json'))
            assert x['archive']==freeze(R/'base')
            module=globals()[f+'19']
            assert x['script']==sha(Path(module.__file__))
            jobs=[(m,row['peer'],row['seed'],len(row['counts'][0]),'revised/src')for row,m in zip(x['rows'],x['maps'],strict=True)]
            y=list(pool.map(module.one,jobs))
            assert sig==freeze(B/'src')
            save(B/'logs'/(f+'-src.json'),{**x,'rows':y,'archive':sig,'driver':sha(Path(__file__))})
if __name__=='__main__':
    (unseen if sys.argv[1]=='unseen' else rerun_pg)(int(sys.argv[2]))


