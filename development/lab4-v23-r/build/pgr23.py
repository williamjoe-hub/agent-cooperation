from audit23 import *
F=R/'revised'
ph.TAGS[23]=F/'src'
def compare():
    base=freeze(R/'base');sig=freeze(F/'src')
    prev=read(R/'logs/unseen-pg.json')
    assert prev['base']==base
    orig=read(OUT/'v22.json')['raw']+read(OUT/'trial-v22.json')['rows']+prev['rows'][0]
    jobs=[(23,r['idx'],r.get('trial',0),r['seed'],r['n'])for r in orig]
    with ProcessPoolExecutor(4)as pool:rows=list(pool.map(test,jobs))
    score={}
    for b,e in ((0,7),(7,17),(17,25)):
        v=stats(orig[b:e],rows[b:e]);print(b,v['all'],flush=True);score[b]=v
    assert sig==freeze(F/'src')
    save(F/'logs/pg.json',dict(base=base,archive=sig,rows=rows,summary=score))
if __name__=='__main__':compare()

