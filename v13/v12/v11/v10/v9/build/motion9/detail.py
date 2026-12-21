from stats import *
ref={}
for r in rows(sys.argv[1:]):
    key=r["g"],r['f'],r['name']
    if r['mode']=='base':ref[key]=r;continue
    if key not in ref:continue
    for j,(a,b) in enumerate(zip(r['orders'],ref[key]['orders'])):
        if abs(a-b)<3:continue
        v=ref[key]['stats'][j]
        print(r['mode'],*key,j,b,a,a-b,'uses',r['stats'][j][-1],round(v[2]/400,2),round(v[3]/400,2),v[4],v[8],v[10])
