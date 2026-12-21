"""Export only independently replayed, improved joint schedules."""
from explore import *
import importlib.util,hashlib
sys.path.append(str(V.parent/'build/self7'))
spec=importlib.util.spec_from_file_location("prior_merge", V.parent/'build/self7/merge.py')
merger=importlib.util.module_from_spec(spec)
spec.loader.exec_module(merger)
from routes10 import improve

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def main():
    names=sys.argv[1:] or ['try1']
    m=maps[9]
    o=initial(m,0)
    k=kitchen(o)
    key=tuple(map(tuple,o['objects']))
    base=R/'base/skills.npz'
    out=D/'extra10.npz'
    data=dict(np.load(base))
    assert tuple(map(tuple,data['board9'].tolist()))==key
    original=len(data['orders9'])
    options=[]
    for name in names:
        rows=json.loads((D/(name+'.json')).read_bytes())
        for row in rows:
            t,s,p=row['times'],tuple(row['start']),row['actions']
            if len(t)<13 or t[-1]>=391:continue
            assert check(s,p,k)==t
            options.append((s,t,p))
            rev=[a//6+6*(a%6) for a in p]
            if check(s[::-1],rev,k)==t:
                options.append((s[::-1],t,rev))
    print('input',len(options),min(t[-1] for s,t,p in options),flush=True)
    n,quota,finish=merger.build(9,data,options)
    assert n and quota==13 and finish<391
    table={q+'0':data[q+'9'][original:] for q in ('poses','orders','move')}
    for s,t,p in zip(*(table[q+'0'].tolist() for q in ('poses','orders','move'))):
        assert check(s,p[:t[12]],k)==t[:13]
    np.savez_compressed(out,board0=data['board9'],**table)
    old=load_library(base)[key]
    aux=load_library(out)[key]
    print('export',n,'finish',finish,flush=True)
    a=merger.coverage(k,old,quota)
    b=merger.coverage(k,aux+old,quota)
    print('coverage',a,b,flush=True)
    record=dict(map=m['id'],source=sha(base),table=sha(out),jobs=names,cutoff=finish,
        n=n,quota=quota,existing=a,expanded=b,
        forecast=(b[0]-a[0])/a[1],weighted=(b[0]-a[0])/a[1]*2/35)
    (D/'summary.json').write_text(json.dumps(record,indent=2))
if __name__=='__main__':main()
