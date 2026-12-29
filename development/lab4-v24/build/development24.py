"""Preserve paired diagnostic scores. These are development comparisons, separate from the locked suites."""
from lab24 import *
from auditfinal24 import FINAL
def compare(m,tag,category):
    out=[];A=[];B=[]
    for path in sorted((D/'pressure'/tag).glob(f'{m}_*.json')):
        u=read(path)
        if u['name'].startswith('pg')!=(category=='warm'):continue
        x=np.array(u['ref']);y=np.array(u['orders']);A.extend(x.ravel().tolist());B.extend(y.ravel().tolist())
        assert x.shape==y.shape and x.shape[0]==2
        out.append(dict(name=u['name'],seed=u['seed'],base=u['ref'],trial=u['orders'],digest=sha(path)))
    a=np.array(A);b=np.array(B)
    return dict(map=m,variant=tag,kind=category,n=int(len(a)),orders=[int(a.sum()),int(b.sum())],delta=float((b-a).mean()),zero=[int((a==0).sum()),int((b==0).sum())],wins=int((b>a).sum()),losses=int((b<a).sum()),records=out)
def go():
    pairs=[compare(m,v,k)for m,v,k in [(1,'jobs-0','raw'),(4,'label-6','warm'),(4,'label-6','raw'),(6,'jobs-0','warm'),(6,'jobs-0','raw'),(7,'label-6','warm')]]
    save(R/'logs/development.json',dict(status='development-only; these results are not the locked score of the release',baseline=ANCHOR,selected=FINAL,pairs=pairs))
    print([(v['map'],v['kind'],v['n'],v['orders'])for v in pairs])
if __name__=='__main__':go()
