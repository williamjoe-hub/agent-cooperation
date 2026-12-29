from stats import *
for r in rows([sys.argv[1]]):
    if r["name"]!=sys.argv[2] or r['f']!='9':continue
    prev=None
    for t,(s,q,h,g,ts,items,a,b,sp,mode,error,reward) in enumerate(r['frames'][int(sys.argv[3])]):
        if prev!=(h,g) or reward:
            print(t,s,q,h,g,*ts,a,b,mode,error,' '.join(str(c)+'='+str(v) for c,v in items))
        prev=h,g
    break
