from bench import *
def identify(j,name,variant,idx=0,n=2):
    m=layout(j);k=core.kitchen(initial(m,0))
    print(j,name,variant,idx,*m['grid'],sep='\n')
    print('O B P X',k.onions,k.plates,k.pots,k.goals)
    for var in variant.split(','):
        p=read(trial(j,name,n,var));tr=p['traces'][idx];i=idx//n
        times=[-1]+[t for t,row in enumerate(tr)if row[8]]+[400]
        waits=sorted([(b-a,a+1,b)for a,b in zip(times,times[1:])],reverse=True)
        print(var,p['scores'][idx],times,'max',waits[:3])
        for _,start,stop in waits[:1]:
            prev=None
            for t in range(start,min(400,stop+1)):
                z=tr[t];a=z[6];b=z[7]
                entry=(z[i]//4,z[1-i]//4,z[2+i],z[3-i],z[4],z[5],'^v><.x'[a]+ '^v><.x'[b])
                if entry!=prev:
                    print(t,*entry)
                    prev=entry
                if t>start+80 and stop>start+100:break
if __name__=='__main__':
    for j,idx in [map(int,x.split(':'))for x in sys.argv[1].split(',')]:
        who=sys.argv[3] if len(sys.argv)>3 else BC[(j+j//8*3)%len(BC)]
        identify(j,who,sys.argv[2],idx)
