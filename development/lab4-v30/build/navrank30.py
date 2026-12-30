from setup30 import *
import collections
def rank():
    import functools
    catalogue=collections.defaultdict(dict)
    @functools.lru_cache(12)
    def baseline(mod):
        scores=0
        for ix in range(mod,40,5):
            for file in (V/'studies/dev/islet').glob(str(ix)+'-w-*.json'):
                raw=read(V/'studies/dev/gale'/file.name)
                scores+=int(np.sum(read(file)['orders'])-np.sum(raw['orders']))
        return scores
    for f in sorted((HOME/'studies/navgrid').glob('*.npz')):
        i,model,mode=f.stem.split('-');idx=int(i)
        with np.load(f)as z:
            tag=(model,mode)
            catalogue[idx%5,tag][idx]=(z['base'],z['delta'])
    for mod in [1,0,2,3]:
        summary=[]
        for (m,model),results in catalogue.items():
            if m!=mod or len(results)<8:continue
            ix=sorted(results)
            a,d=map(np.asarray,zip(*(results[i]for i in ix)));b=a+d
            rows=d.sum(1)
            zero=int((b==0).sum()-(a==0).sum())
            lo=int(rows.min());up=int((rows>0).sum());down=int((rows<0).sum())
            total=int(d.sum())
            lift=total-baseline(mod)
            summary.append((lift-8*max(0,zero)-3*down,model,total,lift,up,down,zero,lo,rows.tolist()))
        print('type',mod,'base',baseline(mod),'N',len(summary))
        for point in sorted(summary,reverse=True)[:3]:print(*point[1:-1])
if __name__=='__main__':rank()

