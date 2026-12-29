"""Per-partner throughput, paired differences and failure counts for isolated development probes."""
from observe import *
def compute(tag,script,names,modes):
    rows=[];labels=[]
    for n in names:
        files=[D/tag/f'{n}-{script}_{mode}.json'for mode in modes]
        data=[read(f)for f in files]
        assert all(r['seeds']==data[0]['seeds']for r in data)
        rows.append(np.asarray([v['orders']for v in data],dtype=int))
        labels.append(n)
    a=np.asarray(rows)
    assert a.ndim==3
    means=a.mean(2)
    base=a[:,0,:]
    print('positions',labels)
    for j,mode in enumerate(modes):
        x=a[:,j,:]
        d=x-base
        print(mode,round(float(x.mean()),4),int((x==0).sum()),int((d>0).sum()),int((d<0).sum()),
              np.round(d.mean(1),2).tolist())
if __name__=='__main__':
    names={'warm':WARM,'mosaic':MOSAIC,'all':WARM+MOSAIC,'oyster':OYSTER}[sys.argv[3]]
    compute(sys.argv[1],sys.argv[2],names,sys.argv[4:])
