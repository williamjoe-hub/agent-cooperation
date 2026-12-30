from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[3]
p=root/'lab4-v29'/'studies'/'chalk'/'gale'
def traces(name):
    return np.load(p/('9-'+name+'.npz'))['tr']
def pretty(name,r=0,c=0,stop=400,detail=False):
    a=traces(name)[r,c]
    print(name,r,c)
    for t,row in enumerate(a[:stop]):
        s,b,h,g,pot1,pot2,m,n,x,y,d,w,cl,co,st,st2,f,q,i,mode,*it=row
        if not detail and x==h and y==g and t>0:continue
        print('%3d %2d%s%s%s %2d%s%s%s %2d %2d %2d %s%s %s %d'%(t,s//4,'^v><'[s%4],'.OXS'[[1,3,5,9].index(h)],'udrl-*'[m],b//4,'^v><'[b%4],'.OXS'[[1,3,5,9].index(g)],'udrl-*'[n],pot1,pot2,d,['','!'][int(cl)],['','!'][int(co)],','.join(map(str,[v for v in it if v>0])),mode))
if __name__=='__main__':
    import sys
    for a in sys.argv[1:]:
        arg=a.split(',')
        pretty(arg[0],*map(int,arg[1:]))
