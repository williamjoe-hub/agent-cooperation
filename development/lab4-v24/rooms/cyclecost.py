from rapid import *
from turn import delay
from brigade24 import events
import time
def main():
    k=kitchen(initial(public()[9],1))
    for cap in range(5):
        for n in range(1,7):
            s,h,p,q,w=43,1,23,23,0
            count=n;cost=0;path=[]
            while count>0:
                options=[]
                for dt,y,c,walk in events(k,s,h,p,q,w,-1):
                    if h==3 and c in (12,21,30,39) and w.bit_count()>=cap:continue
                    eta=dt+delay(k,*y,count-int(c==17),cap,-1)
                    options.append((eta,dt,c,y))
                eta,dt,c,y=min(options)
                cost+=dt
                path.append((c,y[0]//4,dt))
                s,h,p,q,w=y;count-=int(c==17)
            print('cap',cap,'n',n,'dt',cost)
            if n==6:print(' '.join(str(c)+'/'+str(p)+'+'+str(dt) for c,p,dt in path))
        print(delay.cache_info())
if __name__=='__main__':main()

