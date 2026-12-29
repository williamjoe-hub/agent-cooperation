from assay import *
from collections import Counter
def main(tag,mode,names):
    names=[name for name in names if (D/tag/(name+'-'+mode+'.t0.json')).exists()]
    for name in names:
        t=Counter();c=Counter();stage=[Counter()for _ in range(4)]
        for i in (0,1):
            f=D/tag/(name+'-'+mode+f'.t{i}.json')
            for tr in read(f):
                for j,(_,_,h,g,ps,it,u,v,r,x,prob,ll)in enumerate(tr):
                    t[x]+=1
                    if j<6 or len(ll)<6:continue
                    a,b,d=ll[3:]
                    p=prob[3:6]
                    if max(ll[:3])>max(ll[3:]):m='r'
                    elif a>=max(b,d):m='p'
                    elif b>d:m='d'
                    else:m='m'
                    q=tuple('dpm'[i]for i,b in enumerate(p)if b==max(p))
                    c[m]+=1
                    if max(p)<.15:c['?']+=1
                    elif q:c['!'+q[0]]+=1
                    ix=0 if j<18 else 1 if j<45 else 2 if j<130 else 3
                    stage[ix][m]+=1
        n=sum(t.values())/400
        def norm(y):
            return ' '.join(str(k)+str(round(v/n))for k,v in y.most_common())
        print(name,n,norm(t),'|',norm(c),'|',','.join(norm(row)for row in stage[:3]))
if __name__=='__main__':main(*sys.argv[1:3],BC)

