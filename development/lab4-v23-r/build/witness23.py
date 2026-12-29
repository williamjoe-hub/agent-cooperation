from input23 import *
def build(m,exe,bank):
    p=D/'train';code=p/f'witness{m}'
    with code.with_suffix('.nn').open('wb')as fd:
        for name in ('neural','drift','sky','sous','indigo','oak'):
            a=panel(name)
            for x in a.weights:np.asarray(x,'<f4').tofile(fd)
            np.asarray([a.temperature,a.noise],'<f4').tofile(fd)
    folders=[P17/'build/validation',P16/'build/validation',P12/'build/drift12',P13/'build/independent',P13/'build/validation',P18/'build/validation']
    if m==0:folders=[P22/'build/validation'/f'trial{j}' for j in (3,4)]
    elif m not in (5,6):folders+=[P17/'build/validation'/f'trial{j}'for j in (1,3,4,6)]
    with code.with_suffix('.pg').open('wb')as f:
        np.asarray([len(folders)],'i').tofile(f)
        for folder in folders:
            with np.load(folder/f'rl{m}.npz')as w:
                for key in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'):
                    w[key].astype('f').tofile(f)
    allkeys=[]
    for tag,g in [('macro',1),('bring',0),('cool',0),('motion',3),('actor',2)]:
        path=P22/'build/train'/f'{tag}{m}_{g}.data'
        if not path.exists():continue
        x=np.fromfile(path,dtype='u8,u4,u4')
        idx=x['f0'][(x['f2']>0)&(x['f0']<2**57)]
        allkeys.append(idx)
    if m!=0:
        with np.load(P22/f'build/train/witness{m}.npz')as w:allkeys.append(w['keys'])
    states=np.unique(np.concatenate(allkeys));states.tofile(code.with_suffix('.states'))
    subprocess.run([str(exe),str(code)],input=prepare(str(m),bank),check=True)
    prob=np.fromfile(code.with_suffix('.prob'),dtype='f').reshape(len(states),3,6)
    assert np.allclose(prob.sum(2),1,atol=1e-4)
    prob=np.rint(255*prob).astype('u1')
    np.savez(code.with_suffix('.npz'),keys=states,prob=prob)
    print(m,len(states),flush=True)
if __name__=='__main__':
    (D/'train').mkdir(exist_ok=True)
    exe=compile_policy('witness23');bank=makepool()
    with ThreadPoolExecutor(3)as pool:list(pool.map(lambda m:build(m,exe,bank),(0,1,4,6,7,5,9)))
