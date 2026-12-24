"""Conservative V7 selection and paired JAX tests on every affected layout."""
import sys,json,time,argparse,os
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from evaluate7 import R,S,V,h,b,z,ev,mp,check,read_json,write_json,np
B=R/'build'
D=R/'stable'
def train(t):
    with ZipFile(R/'oj.zip') as f:
        names=sorted(f.namelist())
        f.extractall(t)
    g=read_json(B/'graph7/recheck.json')['results']
    a=read_json(B/'orbit7/outcome.json')
    tables=dict(np.load(S/'values.npz'))
    gate=dict(np.load(S/'gate.npz'))
    backup=dict(np.load(V/'src/values.npz'))
    enabled=np.load(V/'src/gate.npz')['enabled']
    active=[];support={};affected=set()
    for i in gate['selected7'].tolist():
        ds=[]
        for record in g:
            if record['idx']!=i:continue
            old,new=record['modes']['v6'],record['modes']['best']
            for x,y in zip(old,new,strict=True):
                assert (x['seed'],x['role'])==(y['seed'],y['role'])
                ds.append(y['orders']-x['orders'])
        assert len(ds)==96
        tail=sum(sorted(ds)[-2:])
        support[i]=dict(net=sum(ds),two=tail)
        if 2*tail<=sum(ds):
            active.append(i)
        else:
            affected.add(i)
            for k in ('key','board','q','a'):
                tables[k+str(i)]=backup[k+str(i)]
            gate['enabled'][i]=enabled[i]
    gate['selected7']=np.array(active,dtype='i1')
    align=dict(np.load(S/'alignment.npz'))
    for key in list(align):
        idx=key[5:]
        if min(a[idx]['partners'].values())<0:
            del align[key]
            affected.add(int(idx))
    for name,data in [('values',tables),('gate',gate),('alignment',align)]:np.savez_compressed(t/(name+'.npz'),**data)
    assert sorted(affected)==[2,9]
    for name in names:
        if name not in ('values.npz','gate.npz','alignment.npz'):assert (t/name).read_bytes()==(S/name).read_bytes()
    for i in range(10):
        if i not in affected:
            with np.load(S/'values.npz') as orig:
                for k in ('board','q','a','key'):assert np.array_equal(orig[k+str(i)],tables[k+str(i)])
    assert all(np.array_equal(align[n],np.load(S/'alignment.npz')[n]) for n in align)
    # The only modified model inputs are tied to the two exact public grids.
    public=ev.maps_for('quick')
    boards=[tables['board'+str(i)].tolist() for i in affected]
    from dynamics import initial
    assert all((initial(m,0)['objects'] in boards)==(i in affected) for i,m in enumerate(public))
    for m in z.plan()[10:]+ev.maps_for('final')[10:]:assert initial(m,0)['objects'] not in boards
    D.mkdir(exist_ok=True)
    with ZipFile(D/'oj.zip','w') as f:
        for name in names:
            info=ZipInfo(name,(2026,1,1,0,0,0))
            info.create_system=3;info.external_attr=0o100644<<16
            f.writestr(info,(t/name).read_bytes(),compress_type=ZIP_DEFLATED)
    with ZipFile(D/'oj.zip') as f:
        assert f.testzip() is None
        assert all(f.read(name)==(t/name).read_bytes() for name in names)
    log=dict(source=ev.sha(R/'oj.zip'),archive=ev.sha(D/'oj.zip'),support=support,active=active,
             alignment=list(align),affected=sorted(affected),hashes=z.freeze(t))
    write_json(D/'selection.json',log)
    return log

def work(job):
    src,index,suite,extra,finger=job
    assert z.freeze(src)==finger
    spec=ev.maps_for('quick')[index]
    if extra:
        seed=ev.seed_config
        ev.seed_config=lambda i,m:seed(i+4700,m)
    if suite=='zoo':
        _,rows=z.run((index,spec,src,finger))
    elif suite=='neural':
        _,rows=h.trial((index,spec,src,h.fingerprint(src)))
    else:
        sys.path.insert(0,str(src))
        b.SRC=src
        b.manifest=lambda:sorted(finger['agent'])
        _,r=b.run_one((index,spec,'final',16,b.snapshot()))
        rows=r['rows']
    assert Path(sys.modules['submission'].__file__).resolve()==src/'submission.py'
    return dict(candidate='v7' if src==S else 'stable',extra=extra,index=index,suite=suite,rows=rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--rebuild',action='store_true')
    args=p.parse_args()
    old=check()
    with TemporaryDirectory() as tmp:
        t=Path(tmp).resolve()
        info=train(t)
        print(info['archive'],info['active'],info['alignment'],flush=True)
        if args.rebuild:return
        # Reset the policy process for each task. Read back the candidate ZIP.
        src=t/'archive'
        with ZipFile(D/'oj.zip') as f:f.extractall(src)
        jobs=[(source,i,suite,extra,fp)
              for extra in (False,True)
              for suite in (('zoo','neural') if extra else ('zoo','neural','rules'))
              for i in (9,2)
              for source,fp in ([(src,info['hashes']),(S,old)] if extra else [(src,info['hashes'])])]
        start=time.perf_counter()
        trials=[]
        with mp.get_context('spawn').Pool(args.workers,maxtasksperchild=1) as pool:
            for d in pool.imap_unordered(work,jobs,chunksize=1):
                print(len(trials)+1,d['candidate'],d['index'],d['suite'],d['extra'],round(time.perf_counter()-start,2),flush=True)
                trials.append(d)
        assert check()==old and ev.sha(D/'oj.zip')==info['archive']
        write_json(D/'tests.json',dict(archive=info['archive'],script=ev.sha(Path(__file__)),seconds=time.perf_counter()-start,
              workers=args.workers,trials=trials))
if __name__=='__main__':main()

