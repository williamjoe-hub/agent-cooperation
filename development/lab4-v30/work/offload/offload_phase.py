from offload_show import *
from collections import Counter
names=['live0-128','live1-160','live2-128','live3-96','live4-128','live5-160','live6-192','live64-96','live49-192','live51-160','live51-32','live52-128','live54-128','tulip','patient','delivery','jade','plum']
def phase(a):
    s,b,h,g,p,q,m,n,x,y,d,w,cl,co,st,st2,f,u,i,mode,stock,*rest=a.T
    cond=(s//4==31)&(h==1)&(q==21)&(p==23)&(w==1)&((stock==30)|(stock==21))&(np.roll(h,1)==3)&(np.roll(m,1)==5)
    for t in np.flatnonzero(cond):
        if t>350:continue
        fetch=np.flatnonzero((g[t:]==1)&(y[t:]==3))
        fill=np.flatnonzero((g[t:]==3)&(y[t:]==1)&(u[t:]==32))
        time=fill[0] if len(fill)else 999
        yield t,b[t]//4,g[t],stock[t],time,mode[t],int(d[:t].sum()),int(((g[:t]==3)&(y[:t]==1)&(u[:t]==32)).sum()),int(((g[:t]==9)&(y[:t]==1)&(u[:t]==17)).sum())
if __name__=='__main__':
    def freq(vals,k=4):return str(Counter(vals).most_common(k))
    for name in names:
        A=traces(name)
        allp=[entry for a in A.reshape(-1,400,24)for entry in phase(a)]
        qual=[e for e in allp if (e[1]%9<=2 or e[1]==48) and e[2] in (1,3) and e[6]>0 and e[7]>0]
        print(name,len(allp),len(qual),'cell',freq([e[1]for e in qual]),'hand',freq([e[2]for e in qual]),'shelf',freq([e[3]for e in qual]),'times',freq([e[4]for e in qual]),'sent',freq([e[8] for e in qual]))
