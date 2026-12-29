from input20 import *
T=D/'train'
def label(m,g,tag):return T/(tag+str(m)+'_'+str(g))
def launch(job):
    m,g,opts,bank,exe=job
    out=label(m,g,opts.tag)
    data=prepare(str(m),bank)
    records=read(D/'corpus'/f'{m}-{g}.json')
    score=np.mean([row[2] for row in records])
    files=sorted((D/'corpus').glob(f'{m}-{g}-*.bin'))
    demos=b''.join(p.read_bytes()for p in files)
    assert len(demos)>0
    out.with_suffix('.demo').write_bytes(demos)
    if g==2:
        folders=[P17/'build/validation',P16/'build/validation',P12/'build/drift12',P13/'build/independent',P13/'build/validation']
        if m not in (5,6):folders+=[P17/'build/validation'/f'trial{j}'for j in (1,3,4,6)]
        with out.with_suffix('.bin').open('wb')as f:
            np.asarray([len(folders)],'i').tofile(f)
            for folder in folders:
                with np.load(folder/f'rl{m}.npz')as w:
                    for key in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'):
                        w[key].astype('f').tofile(f)
    args=[str(exe),str(out),str(g),str(opts.cap),str(score*opts.target/400),str(opts.gamma),str(opts.style)]
    start=time.perf_counter()
    log=out.with_suffix('.log')
    with log.open('wb')as fd:
        result=subprocess.run(args,input=data,stdout=fd,stderr=subprocess.PIPE)
    if result.returncode:raise RuntimeError((args,result.returncode,result.stderr.decode(errors='replace')))
    results=log.read_text().splitlines();file=out.with_suffix('.data')
    dt=time.perf_counter()-start
    print(m,g,round(score,2),round(dt,1),results[-2:],flush=True)
    save(out.with_suffix('.json'),dict(training=vars(opts),board=m,group=g,performance=score,duration=dt,results=results,demos=hashlib.sha256(demos).hexdigest(),data=sha(file)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('maps',nargs='+',type=int)
    p.add_argument('--cap',type=int,default=380000);p.add_argument('--target',type=float,default=1.01)
    p.add_argument('--groups',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--workers',type=int,default=7)
    p.add_argument('--style',type=int,default=-1);p.add_argument('--gamma',type=float,default=.987)
    p.add_argument('--compile',action='store_true')
    a=p.parse_args();exe=D/('future20.exe'if os.name=='nt'else 'future20')
    if a.compile or not exe.exists():exe=compile_policy('future20')
    bank=makepool()
    jobs=[(m,g,a,bank,exe)for m in a.maps for g in a.groups if (D/'corpus'/f'{m}-{g}.json').exists()]
    with ThreadPoolExecutor(a.workers)as pool:list(pool.map(launch,jobs))

