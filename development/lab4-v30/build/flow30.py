from setup30 import *
import argparse,collections
def data(pool,tag,m):
    directory=HOME/'studies'/pool/tag
    files=sorted(directory.glob(str(m)+'-*.npz'))
    if not files:
        directory=V/'studies'/pool/(tag if tag!='islet' else 'gale')
        files=sorted(directory.glob(str(m)+'-*.npz'))
    for f in files:
        s=read(f.with_suffix('.json'));group=s['group']
        with np.load(f) as p:arr=p['tr']
        for i,seeds in enumerate(arr):
            for j,tr in enumerate(seeds):
                yield group,s['name'],i,j,tr
def features(m,tr):
    width=len(public()[m]['grid'][0]);grid=''.join(public()[m]['grid'])
    sites=np.array([x=='P'for x in grid])
    a=tr
    val=[a[:,10].sum()]
    for k in range(2):
        h=a[:,2+k];dest=a[:,16+k];hands=a[:,8+k]
        feed=(h==3)&(hands==1)&sites[dest]
        dishes=(h==5)&(hands==9);stock=(h==1)&(hands!=1)&np.array([grid[x]=='W'for x in dest])
        val.extend([feed.sum(),dishes.sum(),((h==9)&(hands==1)).sum(),stock.sum(),(a[:,6+k]==4).sum(),(a[:,12+k]>0).sum(),(a[:,14+k]>0).sum(),(h==3).sum(),(h==5).sum()])
    val.extend([(tr[:,4:6]==0).sum(),((tr[:,4:6]>0)&(tr[:,4:6]<=19)).sum(),(tr[:,11]>0).sum()])
    return np.array(val,dtype=float)
def show(m,tr,st,en):
    width=len(public()[m]['grid'][0]);grid=''.join(public()[m]['grid'])
    for t,row in enumerate(tr):
        if st<=t<en and (5 in row[6:8] or t%10==0):
            print('%3d'%t,*(str(row[n]//4).rjust(2)+'-'+'? ?O?D???S'[row[n+2]]+'^v><.X'[row[6+n]]+(grid[row[16+n]]if row[6+n]==5 else ' ')for n in range(2)),row[4:6],row[11],row[19])
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('m',type=int);a.add_argument('--tag',default='islet');a.add_argument('--pool',default='chalk');a.add_argument('--view',nargs=3);a.add_argument('--begin',type=int,default=0);a.add_argument('--end',type=int,default=400);a.add_argument('--names',action='store_true')
    a=a.parse_args();groups=collections.defaultdict(list)
    for g,n,i,j,tr in data(a.pool,a.tag,a.m):
        if a.view:
            if [n,str(i),str(j)]==a.view:show(a.m,tr,a.begin,a.end)
        else:groups[n if a.names else g].append(features(a.m,tr))
    if not a.view:print('orders | add scoop sell takeFromCounter wait hit still onion dish | same for partner | ready cooking stock')
    for key,rows in groups.items():
        print(key,len(rows),' '.join('%.1f'%v for v in np.mean(rows,axis=0)))

