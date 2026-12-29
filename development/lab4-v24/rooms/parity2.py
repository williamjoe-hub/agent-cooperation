from quick import *
def main(tag,mode):
    k=kitchen(initial(public()[9],1))
    for name in WARM+MOSAIC:
        samples=errors=0
        for i in (0,1):
            obj=read(D/tag/(name+'-'+mode+'.json'))
            seeds=[s+2-i for s in obj['seeds']]
            actor=Quick(Fixed(name,seeds,1-i),k)
            traces=read(D/tag/(name+'-'+mode+f'.t{i}.json'))
            for j,tr in enumerate(traces):
                for t,(s,b,h,g,p,it,u,v,*_)in enumerate(tr):
                    z=(s,b,h,g,tuple(p),tuple(map(tuple,it)))if i==0 else (b,s,g,h,tuple(p),tuple(map(tuple,it)))
                    samples+=1;errors+=int(actor.act(z,t,j)!=v)
        print(name,'action parity',samples-errors,'/',samples)
if __name__=='__main__':main(*sys.argv[1:])
