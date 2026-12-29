from lab25 import *
def show(tag,x=3,groups=None,show=False,side=None,by='overall'):
    if ':'in tag:part,tag=tag.split(':')
    else:part='onset_a'
    file=D/'forks'/f'{part}_{tag}.json'
    if not file.exists():return
    d=read(file)
    family=np.array(d['family']);base=np.array(d['base'])
    mask=np.ones(len(family),bool)
    if groups is not None:mask&=np.isin(family,groups)
    if side is not None:mask&=np.array(d['side'])==side
    cl=list(dict.fromkeys(family[mask].tolist()));r=[]
    for row in d['rows']:
        g=np.array(row['score'])-base
        means=[g[(family==c)&mask].mean()for c in cl]
        u=g[mask]
        key=round(float(u.mean()),4) if by=='overall' else np.mean(means)if by=='macro' else means[cl.index(by)] if by in cl else u.mean()
        r.append((key,row['at'],row['mode'],row['flag'],round(u.mean(),3),((u+base[mask])==0).sum(),*means))
    print(tag,side if side is not None else '',len(r),'n=',len(base[mask]),'base',round(float(base[mask].mean()),3),'Z',(base[mask]==0).sum(),cl)
    for item in sorted(r,reverse=True)[:x]:print(*item[1:6],*np.round(item[6:],3))
if __name__=='__main__':
    for name in sys.argv[1:]:show(name)

