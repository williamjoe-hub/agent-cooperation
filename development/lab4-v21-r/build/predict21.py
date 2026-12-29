from input21 import *
def build(m,exe,bank):
    p=D/'train';code=p/f'witness{m}'
    with code.with_suffix('.nn').open('wb')as fd:
        for name in ('neural','drift','sky','sous','indigo','oak'):
            a=panel(name)
            for x in a.weights:np.asarray(x,'<f4').tofile(fd)
            np.asarray([a.temperature,a.noise],'<f4').tofile(fd)
    folders=[P17/'build/validation',P16/'build/validation',P12/'build/drift12',P13/'build/independent',P13/'build/validation']
    if m not in (5,6):folders+=[P17/'build/validation'/f'trial{j}'for j in (1,3,4,6)]
    with code.with_suffix('.pg').open('wb')as f:
        np.asarray([len(folders)],'i').tofile(f)
        for folder in folders:
            with np.load(folder/f'rl{m}.npz')as w:
                for key in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'):
                    w[key].astype('f').tofile(f)
    allkeys=[]
    for g in (1,0,3):
        x=np.fromfile(p/f'cycle{m}_{g}.data',dtype='u8,u4,u4')
        allkeys.append(x['f0'][x['f2']>0])
    for f in (P20/'build/corpus').glob(f'{m}-*-*.bin'):
        x=np.fromfile(f,dtype='u8,u1,u1,u2,u4');allkeys.append(x['f0'])
    states=np.unique(np.concatenate(allkeys)); states.tofile(code.with_suffix('.states'))
    subprocess.run([str(exe),str(code)],input=prepare(str(m),bank),check=True)
    prob=np.fromfile(code.with_suffix('.prob'),dtype='f').reshape(len(states),3,6)
    assert np.allclose(prob.sum(2),1,atol=1e-4)
    prob=np.rint(255*prob).astype('u1')
    np.savez(code.with_suffix('.npz'),keys=states,prob=prob)
    print(m,len(states),flush=True)
if __name__=='__main__':
    (D/'likelihood21.h').write_bytes((D/'orbit21.cpp').read_text().split('int main(')[0].encode())
    exe=compile_policy('predict21');bank=makepool()
    with ThreadPoolExecutor(3)as pool:list(pool.map(lambda m:build(m,exe,bank),(9,4,7,1,6,5)))


