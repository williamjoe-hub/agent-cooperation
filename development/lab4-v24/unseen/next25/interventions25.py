"""Locate each first intervention on a fixed, unchanged trajectory."""
from paired25 import *
def first(mod,k,tr,i):
    r=mod.History()
    for t,x in enumerate(tr):
        if x[9] or t==0 or tr[t-1][9]:continue
        u=mod.attempt(k,x[:6],i,r,400-t)
        if u is not None:return t,x[i]//4,x[1-i]//4,u,x[6],x[2:4]
        r.a=x[6]
def main(selection,groups,n,ref,names):
    mods={}
    for var in names.split(','):
        name,_,mode=var.partition('-')
        mods[var]=importlib.import_module(name),int(mode or 0)
    count={k:0 for k in mods}
    for j in ranges(selection):
        for group in groups.split(','):
            name=name_for(j,group)
            d=load(j,name,n,ref)
            k=core.kitchen(initial(d['m'],0))
            for v,tr in enumerate(d['traces']):
                acts=[]
                for key,(mod,mode)in mods.items():
                    mod.MODE=mode
                    found=first(mod,k,tr,v//n)
                    if found:count[key]+=1
                    acts.append(found)
                if any(acts):print(j,FAMS[j%4],name,v,d['scores'][v],*acts,flush=True)
        if mem()[-1]>300:purge()
    print(count)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],int(sys.argv[3]),*sys.argv[4:])
