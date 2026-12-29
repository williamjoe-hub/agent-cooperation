from lab24 import *
def grid(m,keys=None,n=18):
    root=D/'study'/str(m)
    data={x['tag']:x for x in (read(p)for p in sorted(root.glob(f'*_{n}.json')))}
    keys=keys or list(data)
    sample=data[keys[0]]
    everyone=sample['train']+sample['dev']
    vals=np.stack([np.asarray(data[k]['values'])for k in keys],axis=1)/n
    return everyone,len(sample['train']),keys,vals
def show(m,detail=False):
    people,end,keys,v=grid(m)
    print('map',m,'train',end,'books',' '.join(keys))
    for g in (0,1):
        j=[i for i,n in enumerate(people) if n.startswith('pg')==bool(g)]
        for split in (0,1):
            x=v[[i for i in j if (i>=end)==split],:,0]
            print('warm'if g else'raw',split,' '.join('%.2f'%y for y in x.mean(0)),'oracle %.2f' %x.max(1).mean())
    if detail:
        for n,a in zip(people,v):
            if not n.startswith('pg'):continue
            print(n,' '.join('%.1f'%x for x in a[:,0]),*np.round(a.mean(0)[[5,6,7,11,12,13]],1).tolist())
if __name__=='__main__':
    for m in sys.argv[1:]:show(int(m))
