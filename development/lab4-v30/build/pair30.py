"""Compare same seeds, roles, opponents and board; report pairwise deltas by source."""
from setup30 import *
import fnmatch,collections,argparse
def sources(st,tag,m):
    for path in (HOME,V,R27):
        directory=path/'studies'/st/tag
        if any(directory.glob(f'{m}-*.json')):return directory
    if tag=='islet'and st in ('chalk','stove','rust','held')and m not in (5,7,9):return sources(st,'gale',m)
    return None
def delta(st,tag,base,show=False):
    groups=collections.defaultdict(list)
    candidates=HOME/'studies'/st/tag
    if not candidates.exists():candidates=V/'studies'/st/tag
    memo={}
    for f in candidates.glob('*.json'):
        m=int(f.name.split('-')[0])
        if m not in memo:memo[m]=sources(st,base,m)
        root=memo[m]
        if root is None or not (root/f.name).exists():continue
        a,b=read(root/f.name),read(f)
        assert a['seeds']==b['seeds']
        assert all(a['cfg'][k]==b['cfg'][k]for k in ('peer','n','engine','map','seed'))
        name=a['family'] if st not in ('chalk','stove','rust','held')else m
        x,y=map(lambda row:np.asarray(row['orders']),(a,b))
        groups[name,a['group']].append((m,x,y))
    print(st,tag,'relative',base)
    for (g,k),q in sorted(groups.items()):
        a,b=np.stack([np.array(x[1:]) for x in q],axis=1)
        u=b-a
        bymap={j:round(np.mean([c-d for i,d,c in q if i==j]),2) for j in sorted(set(i for i,d,c in q))}
        print(g,k,u.size,'%.3f'%a.mean(),'%+.3f'%u.mean(),'diff%+d'%u.sum(),'zeros%+d'%int((b==0).sum()-(a==0).sum()),[round(float(h),2) for h in u.mean((0,2))],list(bymap.values())if show else '')
def solo(tag,ref='gale',st='dev'):
    root=HOME/'studies/joint'/st/tag;alt=(V if ref=='gale'else HOME)/'studies/joint'/st/ref
    alt=alt
    changed=[];a=[];b=[];diff=[]
    for f in sorted(root.glob('*.json')):
        if not (alt/f.name).exists():continue
        current=read(f);prev=read(alt/f.name)
        assert all(current['cfg'][k]==prev['cfg'][k]for k in ('seed','layout','n'))
        d=current['score']-prev['score']
        if d!=0:changed.append((f.stem,d))
        diff.append(d);a.append(prev);b.append(current)
    print(tag,len(a),'score',round(np.mean(diff),4)if a else'-',changed)
    if not a:return
    for group in (a,b):print('wall %d peak %.3f'%(sum(x['elapsed']for x in group),max(x['peak']for x in group)))
if __name__=='__main__':
    pr=argparse.ArgumentParser()
    pr.add_argument('pools');pr.add_argument('pattern');pr.add_argument('base',default='islet',nargs='?')
    pr.add_argument('--detail',action='store_true')
    a=pr.parse_args()
    for pool in a.pools.split(','):
        if pool=='solo':solo(a.pattern,a.base);continue
        dirs=list((HOME/'studies'/pool).glob(a.pattern))
        for d in dirs:
            if d.is_dir():delta(pool,d.name,a.base,a.detail)

