from bench import *
def ratio(k):
    o,x=k.onions[0],k.goals[0]
    return k.link[o,x],min(k.link[o,p]+k.link[p,o]for p in k.pots)
def pick(k):
    passage,run=ratio(k)
    return k.ring and passage>=run
if __name__=='__main__':
    selected=[]
    for j in ranges(sys.argv[1]):
        k=core.kitchen(initial(map_for(j),21000263))
        if pick(k):selected.append(j)
    print(len(selected),','.join(map(str,selected)))

