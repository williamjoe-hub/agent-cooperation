from input23 import *
def launch(job):
    m,g,opts,bank,exe=job
    p=D/'train'/f'{opts.tag}{m}_{g}'
    if g==3:
        with p.with_suffix('.nn').open('wb')as fd:
            for name in ('neural','drift','sky','sous','indigo','oak'):
                a=panel(name)
                for x in a.weights:np.asarray(x,'<f4').tofile(fd)
                np.asarray([a.temperature,a.noise],'<f4').tofile(fd)
    if g==2:
        folders=[P17/'build/validation',P16/'build/validation',P12/'build/drift12',P13/'build/independent',P13/'build/validation']
        if m not in (5,6):folders+=[P17/'build/validation'/f'trial{j}'for j in (1,3,4,6)]
        with p.with_suffix('.pg').open('wb')as f:
            np.asarray([len(folders)],'i').tofile(f)
            for folder in folders:
                with np.load(folder/f'rl{m}.npz')as w:
                    for key in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'):
                        w[key].astype('f').tofile(f)
    files=sorted((P20/'build/corpus').glob(f'{m}-{min(g,1)if g==3 else g}-*.bin'))
    demo=b''.join(f.read_bytes() for f in files)
    assert demo
    p.with_suffix('.demo').write_bytes(demo)
    expected=dict(zip([1,4,5,6,7,9],[15.,13.,10.6,13.5,11.6,9.7] if g==0 else [13,9.,9.6,11,10.,6.8] if g!=2 else [10.,7.,8.5,7.,9.,3.5]))[m]
    args=[str(exe),str(p),g,opts.cap,opts.style,opts.shelves,expected*opts.target,opts.gamma,opts.penalty,opts.width]
    start=time.perf_counter()
    with p.with_suffix('.log').open('wb')as f:
        proc=subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.PIPE,input=prepare(str(m),bank))
    if proc.returncode:raise ValueError((p,proc.returncode,proc.stderr.decode(errors='replace')))
    rows=p.with_suffix('.log').read_text().splitlines()
    print(m,g,round(time.perf_counter()-start,1),rows[0],rows[-1],flush=True)
    save(p.with_suffix('.json'),dict(m=m,g=g,config=vars(opts),head=sha(D/'deadline23.cpp'),demo=hashlib.sha256(demo).hexdigest(),rows=rows,data=sha(p.with_suffix('.data'))))
if __name__=='__main__':
    (D/'train').mkdir(exist_ok=True)
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('maps',nargs='+',type=int)
    p.add_argument('--cap',type=int,default=750000);p.add_argument('--target',type=float,default=.78)
    p.add_argument('--groups',type=int,nargs='+',default=[0,1,3])
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--style',type=int,default=-1);p.add_argument('--gamma',type=float,default=.987)
    p.add_argument('--shelves',type=int,default=2);p.add_argument('--width',type=int,default=300)
    p.add_argument('--penalty',type=float,default=.45)
    p.add_argument('--compile',action='store_true')
    a=p.parse_args();exe=D/('deadline23.exe'if os.name=='nt'else 'deadline23')
    if a.compile or not exe.exists():exe=compile_policy('deadline23')
    bank=makepool()
    with ThreadPoolExecutor(a.workers)as pool:list(pool.map(launch,[(m,g,a,bank,exe)for m in a.maps for g in a.groups]))

