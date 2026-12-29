from compare import *
def condensed(js,pools,variant,n=2):
    for j in ranges(js):
        for w in pools.split(','):
            profile=partner(j,w)
            d=load(j,profile,n,variant)
            if not d:continue
            ants=[]
            for m,tr in enumerate(d['traces']):
                i=m//n
                pot=[0,0];plate=[0,0];dl=[0,0];idle=[0,0];stable=[0,0];lt=[0,0];count=[0,0]
                for x,y in zip(tr,tr[1:]):
                    for slot in (0,1):
                        rr=i^slot
                        h=x[2+rr];g=y[2+rr]
                        idle[slot]+=int(x[rr]==y[rr] and g==h)
                        if x[rr]//4==y[rr]//4 and h==g:lt[slot]+=1
                        else:lt[slot]=0
                        stable[slot]=max(stable[slot],lt[slot])
                        if g!=h:
                            count[slot]+=1
                            if h==3 and any(ta>20 and tb<ta for ta,tb in zip(x[4],y[4])):pot[slot]+=1
                            if h==5 and g==9:plate[slot]+=1
                            if h==9 and x[8]:dl[slot]+=1
                ants.append((*count,*pot,*plate,*dl,*idle,*stable))
            avg=lambda index:round(sum(a[index]for a in ants)/len(ants))
            print(f'{j:3d} {FAMILIES[j%5][:2]} {profile:8s} {str(d["scores"]):18s} ops{o(avg,0)} O{o(avg,2)} B{o(avg,4)} X{o(avg,6)} idle{o(avg,8)} max{o(avg,10)}')
def o(f,t):return f'{f(t):3d}/{f(t+1):3d}'
if __name__=='__main__':condensed(*sys.argv[1:4])

