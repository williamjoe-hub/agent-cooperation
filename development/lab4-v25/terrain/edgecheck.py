from bench import *
import weather25
def check(mod,start,end,mode):
    name,_,func=mod.partition(':')
    edges=getattr(importlib.import_module(name),func or 'edges')
    total=lost=examples=0
    for j in range(start,end):
        if j%5==3:continue
        k=core.kitchen(initial(map_for(j),0))
        p=partner(j,'rule');d=read(samplefile(j,p,2,CONTROL));sty=STYLES.index(p)
        for y,tr in enumerate(d['traces']):
            i=y//2
            for observation in tr[15::5]:
                z=observation[:6]
                options=edges(k,z,i,sty,mode)
                examples+=1
                if not options:lost+=1
                for target,gain,seq,debt in options:
                    cur=z;served=0
                    for a in seq:
                        b=weather25.predict(k,cur,1-i,sty)
                        cur,r=weather25.joint(k,cur,i,a,b)
                        served+=r
                    assert cur==target and served==gain,(j,i,z,seq,cur,target,gain,served)
                    total+=1
        if j%5==0:purge()
    print('verified',mod,start,end,mode,examples,lost,total,guard.mem())
if __name__=='__main__':check(sys.argv[1],*map(int,sys.argv[2:]))
