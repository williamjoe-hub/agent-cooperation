from rapid import *
import restore,sweep,sys
def main(name,mode,seed0):
    cm=public()[9];k=kitchen(initial(cm,2));seeds=[seed0+j*7549 for j in range(12)]
    misses=0
    for i in (0,1):
        actor=Quick(Fixed(name,[s+2-i for s in seeds],1-i),k)
        for j,seed in enumerate(seeds):
            o=initial(cm,seed)
            if j%2:o['players'].reverse()
            z=encode(k,o)
            a=sweep.Guard();b=restore.Guard();last=4
            for t in range(400):
                a.watch(k,z,i,last);b.watch(k,z,i,last)
                x=a.plan(k,z,i,400-t,mode)
                y=b.plan(k,z,i,400-t,mode)
                if x!=y:
                    misses+=1
                    print(name,i,j,t,z,'move',x,y,'plan',a.plans,b.plans,'clock',a.stay,b.reader.still,a.jam,b.reader.clash,a.drain,b.stocking)
                    print('local',a.local[z[i]//4],b.local[z[i]//4],'upper',a.far,b.far,'wait',a.ago,a.touch,b.reader.hand)
                    if misses>=5:return
                    break
                if x is None:x=4
                v=actor.act(z,t,j)
                z,n=step(k,z,*((v,x)if i else(x,v)))
                last=x
    print(name,mode,misses)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),15431931)
