from widepub26 import *
def aimed(m,variant=0):
    def restrict(k,s,c,h):
        pos=c%k.w,c//k.w
        q=s//4%k.w,s//4//k.w
        if m==6 and pos==(2,4):
            if q==(1,4):return h,(8 if variant&1 else 0)&h
            return (2 if variant&2 else 0)&h,h
        if m==7:
            if pos==(4,5):
                return (h,0)if q==(3,5)else(0,h)
            if pos==(4,3):
                return ((4|(2 if variant&1 else 0))&h,0) if q==(3,3) else (8&h,(4|(10 if variant&2 else 0))&h)if q==(4,2)else(0,h)
            if pos==(4,4):
                return (h,0)if q==(3,4)else(0,h)
        if m==4 and pos in [(2,2),(3,2),(4,2),(5,2)]:
            return (h,0)if q[1]==3 else (0,h) if q[1]==1 else (h,h)
        return h,h
    return restrict
def run(m,tag,items,cap):
    dst=WORK/(tag+'.json')
    cases=json.loads(dst.read_text())if dst.exists()else {}
    for (geo,variant,lag,gap,early,dish,limit) in items:
        key=f'{geo}_{variant}_{lag}_{gap}_{early}_{dish}_{limit}'
        if key in cases:continue
        name=f'{tag}_{len(cases)}'
        result=query(m,geo,name,{4:17,5:13,6:17,7:15}[m],mode='known'if m<5 else 'skill',lag=lag,gap=gap,cap=cap,food=3,dish=dish,early=early,limit=limit,filter=aimed(m,variant))
        cases[key]=result
        dst.write_text(json.dumps(cases))
        print(m,key,result.get('states',0)//1000,'best',result.get('min'),result.get('wins'),result.get('total'),result.get('error',''),flush=True)
def trials(m):
    for gap in (5,2):
        if m==6:
            for layout in ['24os,34o,56s','24os,34o,65s','24os,34o','24os,56s','24os']:
                for variant in (1,):
                    for lag in (0,1,4,20):
                        yield layout,variant,lag,gap,21,1,3
        elif m==7:
            for layout in ['43ps,45p','43ops,45p','43ps,45p,44p','43ps,45p,44s']:
                for variant in (2,3) if 'ops'in layout else (2,):
                    for lag in (0,1,4,20):
                        yield layout,variant,lag,gap,23,2,2
        elif m==4:
            for layout in ['32o,42o','32o,42o,22p','32o,42o,52s','32o,42o,22p,52s']:
                for lag in (0,1,4,20):yield layout,0,lag,gap,21,1,2
if __name__=='__main__':
    cap,*labels=sys.argv[1:]
    for m in map(int,labels):run(m,'aim'+str(m),trials(m),int(cap))

