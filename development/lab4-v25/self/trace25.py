from old_public import *
def getbest(i,j=3):
    k,libs=lookup(i)
    rows=libs[j]
    target,ords,moves=min(rows,key=lambda x:(-len(x[1]),x[1][-1]))
    z=tuple(x if x>=0 else -4*x for x in target)+(1,1,(23,)*len(k.pots),())
    return k,z,moves
def trace(i,z,p,stop=134):
    k,_=public(i)
    q=lambda x:f'{x%k.w}{x//k.w}'
    w=lambda t:'-oB?S'[(0,0,0,1,0,2,0,0,0,4)[t]]
    print('map',i,'start',z,'onion',k.onions,'B',k.plates,'P',k.pots,'X',k.goals)
    print('\n'.join(PUBLIC[i]['grid']))
    orders=[];prior=[0,0];seen={};cycles=[]
    for t,ab in enumerate(p):
        if z in seen:cycles.append((t-seen[z],seen[z],t))
        else:seen[z]=t
        zz,d=step(k,z,*ab)
        if d:orders.extend([t+1]*d)
        if 5 in ab and t<stop:
            lines=[]
            for j,a in enumerate(ab):
                x=z[j]//4
                if a==5:
                    target=x+(-k.w,k.w,1,-1)[z[j]%4]
                    c=PUBLIC[i]['grid'][target//k.w][target%k.w]
                    lines.append(f'{t+1-prior[j]:2d} {q(x)} {c}{q(target)} {w(z[j+2])}>{w(zz[j+2])}'.ljust(15))
                    prior[j]=t+1
                else:lines.append((q(x)+' '+w(zz[j+2])).ljust(15))
            print(f'{t+1:3d}',*lines,zz[4],[(q(c),w(h))for c,h in zz[5]])
        z=zz
    print('deliveries',orders,'cycles',sorted(cycles)[:3])
if __name__=='__main__':
    for tag in sys.argv[1:]:
        m=int(tag);k,z,p=getbest(m);trace(m,z,p)

