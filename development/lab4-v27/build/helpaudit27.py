from bench27 import *
def duration(flag):
    t=np.arange(1,1+flag.shape[1])
    return t-np.maximum.accumulate(t*(~flag),axis=1)
def possible(x,delay=13):
    # Same integer condition as Aid before any intervention. Skip conservative
    # style and plate exclusions to include every episode that could be touched.
    delta=(x[:,1:,4:6]-x[:,:-1,4:6])
    hot=x[:,:-1,4:6]
    anychange=np.any(((hot>20)&(delta<0))|((hot<=20)&(x[:,1:,4:6]>20)),axis=2)|(x[:,:-1,10]>0)
    stationary=duration((x[:,:-1,15]>0)&(x[:,:-1,3]==x[:,:-1,9]))
    dry=duration(~anychange)
    return np.any((stationary>=delay)&(dry>=delay+7)&(x[:,1:,18]==0),axis=1)

def analyze(study,tag='base',delay=13):
    if study=='chalk':ms=(0,1,4,5,6,7,9)
    elif study=='fielddev':ms=range(709,829,5)
    elif study=='landdev':ms=range(64,96)
    else:raise ValueError(study)
    file=ROOT/'logs'/('aid-index-%s-%s-%d.json'%(study,tag,delay))
    if file.exists():return read(file)
    results={}
    for m in ms:
        group=names(study,m)
        for label,roster in group.items():
            if label not in ('mid','cold','ppo','pg','rule','bc'):continue
            for p in roster:
                if not path(tag,m,p,study).with_suffix('.npz').exists():continue
                x=tr(tag,m,p,study);ids=possible(x,delay)
                if not np.any(ids):continue
                results.setdefault(str(m),{})[p]=dict(group=label,indices=np.flatnonzero(ids).tolist(),low=(game(tag,m,p,study)[ids].astype(int)).tolist())
    save(file,results);return results
def show(study,delay=13):
    d=analyze(study,delay=delay)
    print(study,delay,len(d),sum(len(f)for f in d.values()),sum(len(a['indices'])for f in d.values()for a in f.values()))
    groups={}
    for m,f in d.items():
        for n,v in f.items():
            key=(m if study=='chalk'else v['group'])
            groups.setdefault(key,[]).extend(v['low'])
    print(' '.join(f'{k}={len(v)}/{sum(r==0 for r in v)}/{np.mean(v):.1f}'for k,v in groups.items()),flush=True)
if __name__=='__main__':
    for st in ['fielddev','landdev','chalk']:
        for d in [13,18,21]:show(st,d)
