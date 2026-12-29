"""Aggregate exactly aligned development trials. Do not count missing pairs."""
from stats import read,D
import json,numpy as np
from collections import defaultdict
import sys
def summarize(labels):
    data=read(labels)
    cols=defaultdict(list)
    for (k,m),v in data.items():
        if m=='base' or (k,'base') not in data:continue
        for f in (k[0],'all'):
            for peer in (k[1],'all'):
                cols[(f,peer,m)].append([data[k,'base'][0],v[0]])
    out=[]
    for key,records in sorted(cols.items()):
        a,b=np.array(records).T;d=b-a
        out.append(dict(family=key[0],name=key[1],mode=key[2],n=len(a),old=float(a.mean()),new=float(b.mean()),net=int(d.sum()),wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),zero=[int((a==0).sum()),int((b==0).sum())]))
    return out
if __name__=='__main__':
    for c in summarize(sys.argv[1:]):
        if c['family']=='all':print(c)

