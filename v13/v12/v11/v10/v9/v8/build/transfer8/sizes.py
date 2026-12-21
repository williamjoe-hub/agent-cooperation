from bench import *
for i in range(85300,85305):
 for f in FAMILIES:
    if f=='handoff': continue
    spec=generate(f,i)
    k=kitchen(initial(spec,0))
    ids,edges,times,decisions,end=exact.records(k,8800)
    print(i,f,len(ids),len(edges),len(times),[len([c for c in k.counters if k.link[o,p] >= k.link[o,c]+k.link[c,p]-1]) for o in k.onions+k.plates for p in k.pots],len([n for n in ids if n[-1]]))
