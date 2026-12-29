from drive import *
def show(name,tag,mode,idx,start,count):
    tr=source(name,tag,mode)[1][idx]
    print(name,tag,mode,idx,sum(r[8]for r in tr))
    for j in range(start,min(400,start+count),10):
        print('%3d'%j,*[f'{s}>{u}-{b}>{v}'for s,b,h,g,p,it,u,v,*_ in tr[j:j+10]])
if __name__=='__main__':
    for arg in sys.argv[1:]:
        n,a,m,b,t,x=arg.split('/')
        show(n,a,m,int(b),int(t),int(x))

