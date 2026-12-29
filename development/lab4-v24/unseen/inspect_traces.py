from bench import *
def desc(k,t,s,z,z1,j):
    if z[2+j]==z1[2+j]:return ''
    c=z[j]//4+(-k.w,k.w,1,-1)[z[j]%4]
    if c in k.pots:tag="AB"[k.pots.index(c)]
    elif c in k.onions:tag='O'
    elif c in k.plates:tag='P'
    elif c in k.goals:tag='G'
    else:tag='s'+str(c)
    return f'{t}{tag}{"___o_p___s"[z1[2+j]]}' if z1[2+j]!=1 else f'{t}{tag}'
def inspect(j,name,n,var,idx=0):
    m=layout(j)
    print(*m['grid'],sep="\n")
    k=core.kitchen(initial(m,0))
    print(k.onions,k.plates,k.pots,k.goals)
    for v in var.split(','):
        pack=read(trial(j,name,n,v))
        seq=pack['traces'][idx]
        i=idx//n
        print(v,pack['scores'][idx])
        acts=[[],[]]
        for t,x in enumerate(seq):
            z=x[:6];a=x[6];b=x[7]
            v,r=step(k,z,*((b,a)if i else(a,b)))
            for u in range(2):
                tag=desc(k,t,u,z,v,u^i)
                if tag:acts[u].append(tag)
            if r or t==399:
                print(' '.join(acts[0]).ljust(47),' | ',' '.join(acts[1]))
                acts=[[],[]]
if __name__=='__main__':
    for j in map(int,sys.argv[1].split(',')):
        inspect(j,RULES[j%3],2,sys.argv[2],int(sys.argv[3])if len(sys.argv)>3 else 0)
