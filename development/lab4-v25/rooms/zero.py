from drive import *
def dump(tag,mode,names):
    for name in names:
        out,trs=source(name,tag,mode)
        for j,tr in enumerate(trs):
            if out['orders'][j]>0:continue
            print(name,j,'cut',out['cuts'][j])
            sub=tr[out['cuts'][j]:]
            for phase in (0,1):
                segment=sub[:len(sub)//2] if phase==0 else sub[len(sub)//2:]
                if not segment:continue
                print(' states',Counter((u[1]//4,u[3])for u in segment).most_common(3),'own',Counter((u[2],u[10])for u in segment).most_common(3),'delivery',segment[-1][:6])
if __name__=='__main__':dump(sys.argv[1],sys.argv[2],[n for g in sys.argv[3:]for n in SETS.get(g,(g,))])

