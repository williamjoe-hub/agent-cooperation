from drive import *
def analyze(name,tag,mode):
    data,trs=source(name,tag,mode)
    keys=Counter()
    for tr in trs:
        qg=Counter()
        for s,b,h,g,p,it,u,v,d,*_ in tr:
            q=b//4
            if g==9 and q not in(15,16,24,25,33,34):
                if q in(42,43,51,52):qg['return']+=1
                if q%9<=2:qg['left']+=1
                if q in(13,22,31,40,49):qg['middle']+=1
            if q==52 and g==9:qg['desk']+=1
            if q==15 and h==5 and min(p)==0:qg['top']+=1
            if q==10 and g==3 and h==1:qg['onion']+=1
            if q%9 in(3,4) and h==3 and s//4%9<=2:qg['alley']+=1
        for x,y in qg.items():
            if y>=6:keys[x]+=y
    return keys
if __name__=='__main__':
    for g in sys.argv[3:]:
        for n in SETS.get(g,(g,)):
            x=analyze(n,sys.argv[1],sys.argv[2])
            if x['return']+x['left']+x['desk']+x['middle']+x['top']:print(n,x)

