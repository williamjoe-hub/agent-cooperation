from bench import *
import market25 as m
if __name__=='__main__':
    for j in ranges(sys.argv[1]):
        if j%5==3:continue
        k=core.kitchen(initial(map_for(j),0));sty=STYLES.index(partner(j,'rule'))
        for mode in ranges(sys.argv[2]):
            before=time.perf_counter()
            table=m.table(k,0,sty,mode)
            dur=round(time.perf_counter()-before,3)
            msg=''
            if table:
                lookup,arcs,times,plan,cut=table
                good=(times[:,1]<20000)
                sample=times[:len(m.seeds(k))]
                alt=sample.min(axis=0)
                msg=f'{len(lookup):4d} {len(arcs):5d} cut{cut:4d} good {good.mean()*100:5.1f} {np.sum(alt<=4000)-1:2d}/400 {[round(t/10,1)for t in alt[1:5]]}'
            print(j,mode,dur,msg,guard.mem(),flush=True)
        purge();guard.pause()
