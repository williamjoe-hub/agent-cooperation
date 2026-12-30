"""Reuse the unmodified lab runner on locked maps and partner snapshots, using a fresh unzip per shard."""
from common29 import *
import argparse,zipfile,contextlib,io
import tournament27 as tour
import compare27 as review
SUITES=('harbor','opal','saffron','cedar')
def archive(tag):
    if tag in ('base','iris','gale'):return tour.packed(tag)
    return WORK/'variants'/tag/'oj.zip'
def ready():
    assert sha(BASE/'oj.zip')==GALE
    tour.R=review.R=WORK
    tour.D27=BUILD
    tour.archive_path=review.archive_path=archive
    for s in SUITES:
        for stem in [s+'-locked','gale-'+s,'iris-'+s,'base-'+s]:
            src=R27/'logs'/(stem+'.json')
            if not src.is_file():continue
            dst=WORK/'logs'/src.name
            if not dst.exists():
                with dst.open('xb')as f:f.write(src.read_bytes())
            assert sha(src)==sha(dst)
def score(tag,suite,ref):
    with contextlib.redirect_stdout(io.StringIO()):
        data=review.compare(tag,suite,ref,False)
    metric=data['blocks'];cost=data['new_cost']
    def value(n):
        x=metric[n]
        return f"{x['new']:.4f} ({x['delta']:+.4f})"
    peak=max(r['cpu']for r in read(WORK/'logs'/f'{tag}-{suite}.json')['rows'])
    print(tag,suite,*[k+' '+value(k) for k in ('overall','self','cross','transfer','public_learned','new_learned','new_multiroom')],flush=True)
    print('B CI',np.round(metric['overall']['limits'],4),'with zero',metric['overall']['zeros'],'batch peak',round(cost['batch'],2),'CPU peak',round(cost['cpupeak'],2),'condition',round(peak,2),'CPU sum',round(cost['cpu']),flush=True)
    assert data['conditions']==120 and cost['init']<30 and cost['cpupeak']<5 and peak<120 and cost['cpu']<1800
    return data
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument("tag");q.add_argument('suites',nargs='+',choices=SUITES)
    q.add_argument('--ref',default='gale')
    q.add_argument('--score',action='store_true')
    q.add_argument('--mod',type=int,default=1);q.add_argument('--offset',type=int,default=0)
    q.add_argument('--only',type=int,nargs='+');q.add_argument('--guard',type=int,default=3400)
    a=q.parse_args();ready()
    assert 0<=a.offset<a.mod
    meta=read(archive(a.tag).parent/'package.json')
    assert sha(archive(a.tag))==meta['archive']
    for name in a.suites:
        a.name=name
        if not a.score:
            assert a.tag not in ('base','iris','gale')
            tour.run(a)
        report=WORK/'logs'/f'{a.tag}-{name}.json'
        if a.score:assert report.exists(),report
        if report.exists()and a.tag!=a.ref:score(a.tag,name,a.ref)

