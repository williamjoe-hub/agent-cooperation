from meta30 import *
def details(m,layout,src,a=0,b=400):
    k,lay,idx=problems(m,layout,0)
    lines=Path(src).read_text().splitlines()
    line=min((l for l in lines if len(l.split())>5),key=lambda l:int(l.split()[3]))
    num,score,goal,due,_,cmd=line.split()
    z=(*list(idx.values())[int(num)][0],1,1,(23,23),())
    for t,c in enumerate(cmd,1):
        acts=divmod(ord(c)-48,6)
        after,r=step(k,z,*acts)
        def display(j):
            pos=after[j]//4;f=pos+(-k.w,k.w,1,-1)[after[j]%4];h=after[j+2]
            letter={1:' ',3:'o',5:'p',9:'s'}[h]
            x=PUBLIC[m]['grid'][f//k.w][f%k.w]+str(f%k.w)+str(f//k.w)if acts[j]==5 else '   '
            return f'{x}{letter} {pos%k.w}{pos//k.w}{"^v><.!"[acts[j]]}'
        if a<=t<=b:print('%3d %s | %s %2d %2d %s'%(t,display(0),display(1),*after[4],''.join(f'{c%k.w}{c//k.w}{ {3:"o",5:"p",9:"s"}[h] } 'for c,h in after[5])))
        z=after
if __name__=='__main__':details(int(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
