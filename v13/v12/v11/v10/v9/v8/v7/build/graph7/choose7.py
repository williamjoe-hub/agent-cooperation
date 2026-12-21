"""Choose high-gain candidates and write a replaceable pair of weights."""
from train import R,D,S,np,json
from statistics import mean
def compare(log):
    x=json.loads((D/(log+'.json')).read_bytes())
    c=x["config"]
    old,new=c["modes"]
    gains={}
    for rec in x["results"]:
        before,after=rec["modes"][old],rec["modes"][new]
        assert len(before)==len(after)==c["n"]
        assert all((a["seed"],a["role"])==(b["seed"],b["role"]) for a,b in zip(before,after))
        gains.setdefault(rec["idx"],{})[rec["sty"]]=mean(b["orders"]-a["orders"] for a,b in zip(before,after))
    return new,gains
def propose():
    picked={}; best={}; all_gains={}
    for name in ("pilot","safe-trial"):
        tag,gains=compare(name)
        all_gains[tag]=gains
        for i,data in gains.items():
            delta=mean(data.values())
            if delta>best.get(i,.10) and min(data.values())>=-.125 and data['rush']>=0:
                picked[i]=tag
                best[i]=delta
    print("proposed",picked,best)
    (D/'selection.json').write_text(json.dumps(dict(picked=picked,gains=all_gains),indent=2))
def finalize():
    picked=json.loads((D/'selection.json').read_bytes())['picked']
    tag,gains=compare("recheck")
    assert tag=="best" and sorted(map(int,picked))==sorted(gains)
    table=dict(np.load(R/'src/values.npz'))
    gate=dict(np.load(R/'src/gate.npz'))
    chosen=[]
    for i,x in gains.items():
        rules=mean(x[k] for k in ("balanced","patient","delivery","rush"))
        others=mean(x[k] for k in ("neural","team"))
        overall=mean(x.values())
        print(i,x,rules,others,overall)
        if rules<=0 or overall<=0 or min(x.values())<-.25:continue
        chosen.append(i)
        with np.load(D/f'{picked[str(i)]}-{i}.npz') as data:
            for k in ('key','q','a','board'):
                table[k+str(i)]=data[k]
        gate['enabled'][i]=True
    gate['selected7']=np.array(chosen,dtype='i1')
    for name,content in [('values',table),('gate',gate)]:
        np.savez_compressed(D/(name+'.npz'),**content)
    (D/'final.json').write_text(json.dumps(dict(selected=chosen,deltas=gains),indent=2))
    print("chosen",chosen)
if __name__=='__main__':
    import sys
    if '--final' in sys.argv:finalize()
    else:propose()

