from drive import *
def tall(time,tag='foundation',groups=('rules','bc','pg','aurora','recruit','bonus','fresh')):
    print(time,'t, err%, fed, cup, sold, takes, idle, pg, rule, fit, warm, margin, warm?, raw?')
    for group in groups:
        refs=[]
        for name in SETS[group]:
            data,trs=source(name,tag)
            rows=[]
            for tr in trs:
                line=tr[time];r=line[9]
                if r is None:continue
                v=np.array([r[0],100*r[1]/r[0],r[8],r[9],r[11],r[12],r[14]]+[x/10 for x in r[15:]])
                rows.append(v)
            refs+=rows
            if not rows:continue
            print(name,*np.rint(np.mean(rows,axis=0)).astype(int))
        print(group,len(refs),'10/50/90',np.rint(np.percentile(refs,[10,50,90],axis=0)).astype(int).tolist())
if __name__=='__main__':
    for t in map(int,sys.argv[1:]):tall(t)
