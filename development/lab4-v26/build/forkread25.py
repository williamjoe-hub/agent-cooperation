from lab25 import *
def data(path):
    d=read(path);base=np.array(d['baseline'])
    r=d['rows']
    ids=np.asarray(d['peers'])
    group=np.array(d['family'])
    fam=list(dict.fromkeys(group))
    A=np.array([w['score']for w in r]);P=A-base
    side=np.array(d['side'])
    keys=[(w['at'],w['delay'],w['config'])for w in r]
    names=[x[0]for x in d['actors']]
    return d['net'],group,ids,names,keys,base,P,side
def summary(path,detail=False):
    tag,group,ids,names,keys,base,P,side=data(path)
    fam=list(dict.fromkeys(group));j=int(P.mean(1).argmax())
    print(tag,len(P),'score',round(base.mean(),3),keys[j],round(P[j].mean(),3),{f:round(float(P[j,group==f].mean()),2)for f in fam})
    if detail:
        for f in fam:
            pick=group==f;idx=np.argmax(P[:,pick].mean(1))
            print(' ',f,keys[idx],round(P[idx,pick].mean(),2),[(name,round(float(P[idx,ids==q].mean()),2))for q,name in enumerate(names)if (pick&(ids==q)).any()])
if __name__=='__main__':
    for pat in sys.argv[1:]or ['forkA_*']:
        for path in (D/'forks').glob(pat.lstrip('+')+'.json'):
            summary(path,pat.startswith('+'))
