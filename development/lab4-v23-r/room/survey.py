from check import *
def survey(tag,mode=0,verbose=False):
 jobs=sorted((HERE/'cache').glob(f'{tag}_*_*_*_*_{mode}.json.gz'))
 for f in jobs:
    with gzip.open(f,'rt')as stream:data=json.load(stream)
    g=data['map']['grid'];k=kitchen(initial(data['map'],0));ss=[]
    for j,run0 in enumerate(data['runs']):
        x=run0['trace'];i=run0['role']
        stalls=collisions=0
        waits=[]
        for t,z in enumerate(x[:-1]):
            c=k.moves[z[i]][z[6+i]]//4!=x[t+1][i]//4
            collisions+=c
            if z[2:6]==x[t+1][2:6]:stalls+=1
            else:
                if stalls>18:waits.append((t-stalls,stalls))
                stalls=0
        if stalls>18:waits.append((t-stalls,stalls))
        ss.append(f'{run0["score"]}/{collisions}/{sum(b for a,b in waits)}')
        if verbose and (collisions>30 or sum(b for a,b in waits)>100):
            print(*g,sep='\n')
            print(f.stem,'case',j,'score',run0['score'],'waits',waits)
            if waits:
                l,r=max(waits,key=lambda h:h[1]);a=l;b=l+min(17,r)
            else:a,b=0,0
            print([(r[i]//4,r[1-i]//4,r[2+i],r[3-i],r[4],r[6+i],r[7-i])for r in x[a:b]])
    print(f.name[:32],*ss)
if __name__=='__main__':survey(sys.argv[1],verbose=len(sys.argv)>2)

