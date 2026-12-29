from mixgate24 import *
if __name__=='__main__':
    rows=read(D/'mixgate.json')
    for g in ['ppo0','ppo1','ppo2','dev','val','cold','pg','pgval','fixed','rules','unseen']:
        data={p:d for _,p,d in samples(0,[g])}
        vals=[]
        for r in rows:
            if r['g']!=g:continue
            d=data[r['peer']];j=r['idx'];L=d['traces'][j];i=d['runs'][j]['role']
            first=r['start'];t=r['t'];p,q=L[t][4]
            # The nearest feeder position for the upper burner is cell 23.
            loose=any(L[a][1-i]//4!=23 for a in range(max(first,3),9))
            away=any(L[a][1-i]//4==24 for a in range(max(first,3),10))
            conflict=(q<23 or p==23)
            modes=[False,True,first>=9 or loose or conflict,conflict or loose,loose,loose and first<=8,conflict and first<=8 or loose,first>=9 or loose,p<=20 or loose,p<=20 or away or conflict,away or conflict]
            vals.append([(r['a'] if mode else r['s'])-r['b'] for mode in modes])
        print(g,np.array(vals).sum(axis=0).tolist())

