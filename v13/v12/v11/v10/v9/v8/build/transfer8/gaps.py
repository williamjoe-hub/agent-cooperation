from bench import *
for row in json.load(open(D/'initial.json')):
    k=kitchen(initial(generate(row['family'],row['seed']),0))
    if k.bridge:continue
    o,b,x=k.onions[0],k.plates[0],k.goals[0]
    n=sum(row['exact']['orders'])/4
    opts=[]
    def dist(a,b):
        return min(k.link[a,b],min(k.link[a,c]+k.link[c,b] for c in k.counters))
    for p in k.pots:
        direct=5*k.link[o,p]+k.link[p,b]*2+k.link[p,x]+k.link[x,o]
        ideal=5*dist(o,p)+2*dist(p,b)+dist(p,x)+dist(x,o)
        without=4*dist(o,p)+dist(o,p)+dist(p,b)+dist(b,p)+dist(p,x)+dist(x,o)
        opts.append((round(direct),round(ideal),[k.link[o,p],k.link[p,b],k.link[p,x],k.link[x,o]],[dist(o,p),dist(p,b),dist(p,x),dist(x,o)]))
    print(row['family'],row['seed'],n,round(800/n,2),*opts)
