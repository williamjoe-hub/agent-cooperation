"""Alternative transition completion by reversing observed event endpoints."""
def backward(k,physical,ends,groups):
    offsets=(-k.w,k.w,1,-1)
    pots={p:i for i,p in enumerate(k.pots)}
    shelves=set(k.counters)
    o,bowl,goal=k.onions[0],k.plates[0],k.goals[0]
    def undo(key,c,i):
        hands=[key[0],key[1]]
        tm=key[2]
        items=key[3]
        h=hands[i]
        if c==o:
            if h!=3:return
            hands[i]=1
        elif c==bowl:
            if h!=5:return
            hands[i]=1
        elif c==goal:
            if h!=1:return
            hands[i]=9
        elif c in pots:
            j=pots[c]
            val=tm[j]
            if val==23 and h==9:
                old=0;hands[i]=5
            elif h==1 and val!=23:
                old=21 if val==0 else val+1
                hands[i]=3
            else:return
            tm=(tm[0],old)if j else(old,tm[1])
        elif c in shelves:
            inventory=dict(items)
            if h==1 and c in inventory:hands[i]=inventory.pop(c)
            elif h!=1 and c not in inventory:
                hands[i]=1;inventory[c]=h
            else:return
            items=tuple(sorted(inventory.items()))
        else:return
        return hands[0],hands[1],tm,items
    for j,z in enumerate(physical):
        state=z[2:]
        cells=[s//4+offsets[s%4]for s in z[:2]]
        for i,c in enumerate(cells):
            prior=undo(state,c,i)
            if not prior:continue
            if prior in groups:ends[prior][j]=int(c==goal)
            g=cells[1-i]
            first=undo(prior,g,1-i)
            if first and first in groups:ends[first][j]=int(c==goal)+int(g==goal)

