from bench import *
def compare(js,groups,n,variants,detail=False):
    raw=[]
    for j in js:
        for group in groups:
            opts={'rule':[RULES[j%3]],'all':RULES,'bc':[BC[(j+j//8*3)%len(BC)]],'test':[TEST[(j+j//12*5)%len(TEST)]]}.get(group,[group])
            for name in opts:
                paths=[trial(j,name,n,var)for var in variants]
                if not all(p.exists()for p in paths):continue
                packs=[read(p) for p in paths]
                z=np.asarray([p['scores']for p in packs])
                ticks=np.asarray([[tr[-1][-1] for tr in p['traces']]for p in packs])
                wall=np.asarray([p['cost']-p['pre']for p in packs])
                if detail:
                    print(j,FAMS[j%4],name,z.sum(1).tolist(),(z-z[0]).sum(1).tolist(),np.round(ticks.mean(1)).astype(int).tolist(),wall.round(3).tolist(),flush=True)
                raw.append((j,name,z,ticks,wall))
    if not raw:return
    for key,pred in [('combined',lambda j,name:True),*[(fam,lambda j,name,f=fam:FAMS[j%4]==f) for fam in FAMS],*[(who,lambda j,name,w=who:name==w)for who in sorted(set(name for j,name,*_ in raw))]]:
        rows=[(z,t,w)for j,name,z,t,w in raw if pred(j,name)]
        if not rows:continue
        Z,T,W=map(np.asarray,zip(*rows))
        d=Z-Z[:,:1]
        print(key,'n',len(rows)*2*n,'mean',Z.mean((0,2)).round(3).tolist(),'delta',d.mean((0,2)).round(3).tolist(),'ticks',T.mean((0,2)).round(2).tolist(),'ms/e',(1000*W.mean(0)/(2*n)).round().astype(int).tolist(),'zero',(Z==0).sum((0,2)).tolist(),'plus',(d>0).sum((0,2)).tolist(),'minus',(d<0).sum((0,2)).tolist())
if __name__=='__main__':
    compare(range(*map(int,sys.argv[1].split(':'))),sys.argv[2].split(','),int(sys.argv[3]),sys.argv[4].split(','),len(sys.argv)>5)
