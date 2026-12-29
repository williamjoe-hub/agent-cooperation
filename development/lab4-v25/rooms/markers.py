"""Diagnostic view of activation time, conditioning on only the observed prefix."""
from drive import *
import judgement as policy
_trace_cache={}
def paper(k,tr):
    if len(_trace_cache)>=48:_trace_cache.clear()
    key=id(tr);r=_trace_cache.get(key)
    if r is not None and r[0]is tr:return r[1]
    records=[];sig=policy.Signals();last=4
    for t,line in enumerate(tr):
        row=line[9]
        if row is not None:
            sig.watch(k,restore(line,0),0,last)
            if policy.expected(row[0]):
                records.append((t,row,policy.classify(sig,row)))
        last=line[6]
    _trace_cache[key]=(tr,records)
    return records
def cut(k,tr,level):
    d=policy.Track(level)
    for t,row,skills in paper(k,tr):
        share=d.choice(row,skills)
        if share is not None:return t,share
    return 400,0.
def inspect(groups):
    k=kitchen(initial(MAP,6));levels=range(10)
    for g in groups:
        values=[]
        for name in SETS.get(g,(g,)):
            data,trs=source(name)
            for tr in trs:values.append([cut(k,tr,l)for l in levels])
        a=np.asarray(values);t=a[:,:,0];p=a[:,:,1]
        print(g,len(t),'open',(t<400).sum(0).tolist(),'mean',np.rint(t.mean(0)).astype(int).tolist(),'share',(p>.5).sum(0).tolist(),'early',(t<40).sum(0).tolist(),flush=True)
if __name__=='__main__':inspect(sys.argv[1:])

