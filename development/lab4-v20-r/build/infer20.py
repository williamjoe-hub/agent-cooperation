from input20 import *
def build(m,exe,bank):
    p=D/'train';code=p/f'posterior{m}'
    with code.with_suffix('.nn').open('wb')as fd:
        for name in ('neural','drift','sky','sous','indigo','oak'):
            a=panel(name)
            for x in a.weights:np.asarray(x,'<f4').tofile(fd)
            np.asarray([a.temperature,a.noise],'<f4').tofile(fd)
    folders=[P17/'build/validation',P16/'build/validation',P12/'build/drift12',P13/'build/independent',P13/'build/validation']
    folders+=[P17/'build/validation'/f'trial{j}'for j in (1,3,4,6)]
    with code.with_suffix('.pg').open('wb')as f:
        np.asarray([len(folders)],'i').tofile(f)
        for folder in folders:
            with np.load(folder/f'rl{m}.npz')as w:
                for key in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'):
                    w[key].astype('f').tofile(f)
    allkeys=[]
    for n,g in [('relay',1),('action',3),('dense',2),('smooth',1)]:
        x=np.fromfile(p/f'{n}{m}_{g}.data',dtype='u8,f4,f4,i4,i4')
        allkeys.append(x['f0'][x['f4']>0])
    states=np.unique(np.concatenate(allkeys)); states.tofile(code.with_suffix('.states'))
    subprocess.run([str(exe),str(code)],input=prepare(str(m),bank),check=True)
    prob=np.fromfile(code.with_suffix('.prob'),dtype='f').reshape(len(states),3,6)
    assert np.allclose(prob.sum(2),1,atol=1e-4)
    prob=np.rint(255*prob).astype('u1')
    np.savez(code.with_suffix('.npz'),keys=states,prob=prob)
    print(m,len(states),flush=True)
if __name__=='__main__':
    (D/'inference20.h').write_bytes((D/'response20.cpp').read_text().split('int main(')[0].encode())
    exe=compile_policy('infer20');bank=makepool()
    for m in (9,4,7,1):build(m,exe,bank)


