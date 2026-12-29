import json,sys,collections
for key in sys.argv[1:]:
    t=json.load(open("trace"+key+".json"))
    for i,frames in enumerate(t):
        print(key,i)
        counts=collections.Counter((s//4,q//4,h,v,*ts)for s,q,h,v,ts,it,a,b in frames)
        print(" ".join(f"{s}/{q} {h}/{v} {u},{w}:{n}"for (s,q,h,v,u,w),n in counts.most_common(3)))
        if i==0:
            print(' '.join(f"{j}:{s//4}/{q//4}-{h}{v}({ts[0]},{ts[1]}){a}{b}.{it}" for j,(s,q,h,v,ts,it,a,b) in enumerate(frames) if j%24==0))
            print(' '.join(f"{j}f{h}/{v}({ts}) {it}"for j,(s,q,h,v,ts,it,a,b) in enumerate(frames[:100]) if j and (h,v)!=tuple(frames[j-1][2:4])))
