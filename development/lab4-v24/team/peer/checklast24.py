"""Ensure the release entrance matches every post-switch replay."""
from bench24 import *
from types import SimpleNamespace
import lastcall24

def replay(split,n):
    total=novel=hours=triggers=0
    elapsed=peak=0.
    for j,who in jobs(split):
        for name in who:
            path=file(j,name,n,'lastcall24',0)
            if not path.exists():continue
            data=load(path)
            prev=load(file(j,name,n,'crossing24',0))
            k=kitchen(initial(data['map'],0))
            for ix,tr in enumerate(data['traces']):
                total+=1
                i=ix//n
                episode=SimpleNamespace(k=k,role=i,exchange=[],response=SimpleNamespace(
                    reset_motion=lambda:None,generic=SimpleNamespace()))
                start=data['starts'][ix]
                base=prev['traces'][ix]
                triggers+=start<400
                for t,r in enumerate(tr):
                    if t==0 or tr[t-1][9]:continue
                    if t<start:assert base[t][:9]==r[:9]
                    obs=decode(k,r[:6],t)
                    tt=time.perf_counter()
                    action=lastcall24.choose(episode,obs,lambda e,o:base[t][6])
                    dt=time.perf_counter()-tt
                    elapsed+=dt;peak=max(peak,dt)
                    hours+=1
                    assert action==r[6],(split,j,name,ix,t,action,r[6],start)
                    assert bool(getattr(getattr(episode,'lastcall24',None),'go',False))==(t>=start),(split,j,name,t,start)
                novel+=data['scores'][ix]-prev['scores'][ix]
        purge(True)
    row=dict(split=split,games=total,calls=hours,active=triggers,change=novel,microseconds=1e6*elapsed/hours,peak_ms=peak*1e3,memory=memory())
    print(row,flush=True)
    return row

if __name__=='__main__':
    rows=[replay(s,1 if s=='alley-dev'else 2)for s in ('fit','test','transfer','alley-dev','alley-test')]
    (D/'verify-lastcall24.json').write_text(json.dumps(rows,indent=1))

