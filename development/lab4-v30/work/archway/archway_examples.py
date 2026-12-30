from archway_diag import *
def brief(h,start,end):
    for t in range(start,end,12):
        print('%3d'%t,' '.join('%02d%s%s:%02d%s%s'%(r[0]//4,'- -o b   s'[r[2]],'UDRL.I'[r[6]],r[1]//4,'- -o b   s'[r[3]],'UDRL.I'[r[7]]) for r in h[t:t+12]),h[t,19])
for key,g,h in load():
    if key[1] in ('scratch-1-96','supply-1-168','pg24_20','spar92-160','live52-0')and key[2:]==(0,0):print(key);brief(h,0,84)
