"""Train masked PPO policies, one per public layout or sampled layout family."""
from lab19 import *
from core import kitchen
from dynamics import initial
from concurrent.futures import ThreadPoolExecutor
import subprocess,argparse
poolnames=['team','coop','clerk','moss','rose','birch','lilac','weave']
def makeboard(m):
    k=kitchen(initial(m,1))
    t=[str(k.w),str(len(m['grid'])),*(''.join(r).replace(' ','.')for r in m['grid']),str(int(k.ring))]
    pairs=[]
    for i in range(96):
        o=initial(m,107930+i)
        a,b=[(p['position'][1]*k.w+p['position'][0])*4+p['direction'] for p in o['players']]
        pairs.extend(((a,b),(b,a)))
    t+=[str(len(pairs)),*(f'{a} {b}'for a,b in pairs)]
    t.append(' '.join(str(k.pot_cost[g]) for g in k.pots))
    for s in sorted(k.moves):
        t.append(' '.join(str(k.first.get(x,{}).get(s,-1))for x in range(k.w*len(m['grid']))))
    return '\n'.join(t)
def makepool():
    out=[str(len(poolnames))]
    for p in poolnames:
        partner=peer(p)
        a=partner.cfg
        assert a['nav']=='pose'
        out.append(' '.join(map(str,[*a['width'],a['temperature'],a['noise']])))
        for matrix in partner.w:out.append(' '.join(map(str,np.ravel(matrix).tolist())))
    return '\n'.join(out)
def compile_policy(name='shield19'):
    target=D/(name+('.exe'if os.name=='nt'else ''))
    subprocess.run(['g++','-static','-std=c++17','-O3','-march=haswell','-fno-strict-aliasing','-ffast-math','-I'+str(V/'src'),str(D/(name+'.cpp')),'-o',str(target)],check=True)
    return target
def prepare(m,bank):
    ms=[public()[int(m)]] if m.isdigit()else [generate(m,s)for s in range(7110580,7110900)]
    return ('\n'.join([str(len(ms))]+[makeboard(z)for z in ms]+[bank])+'\n').encode()
def launch(args):
    m,config,bank,exe=args
    seed=config.seed+179013*config.group+sum((i+1)*ord(c)for i,c in enumerate(m))
    root=D/'train'
    root.mkdir(exist_ok=True)
    path=root/(config.tag+m)
    data=prepare(m,bank)
    inp=path.with_suffix('.in')
    inp.write_bytes(data)
    cmd=[str(exe),str(path),str(config.cycles),str(seed),str(config.batch),str(config.epochs),str(config.every)]
    cmd.append(str(config.group))
    if config.init:
        cmd.append(str(P18/'build/train'/(config.init.replace('#',m)+'.raw')))
    if config.group in (2,4):
        paths=[P12/'build/drift12',P12/'build/drift12/holdout',P13/'build/validation',P13/'build/independent',P14/'build/validation/group1',P14/'build/validation/group2']
        for prev in (P15,P16,P17,P18):
            for label in ('','trial1','trial2','trial3','trial4','trial5','trial6'):
                folder=prev/'build/validation'/label
                if (folder/('rl'+m+'.npz')).exists():paths.append(folder)
        with path.with_suffix('.bin').open('wb')as f:
            np.asarray([len(paths)],'i').tofile(f)
            for folder in paths:
                for net in ('rl',):
                    with np.load(folder/(net+m+'.npz'))as p:
                        for name in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'):
                            p[name].astype('f').tofile(f)
    with inp.open('rb')as source,path.with_suffix('.log').open('wb')as out:
        result=subprocess.run(cmd,stdout=out,stdin=source,stderr=subprocess.PIPE)
        if result.returncode:raise RuntimeError((cmd,result.returncode,result.stderr.decode(errors='replace')))
    rows=[list(map(float,line.split()))for line in path.with_suffix('.log').read_text().splitlines()]
    rec=dict(trainee=m,config=vars(config),pool=poolnames,seed=seed,source=[sha(D/n) for n in ('shield19.cpp','arena14.h','pass19.h','recall.inc','many18.h')],inputs=hashlib.sha256(data).hexdigest(),trace=rows)
    save(path.with_suffix('.json'),rec);print(m,rows[0],rows[-1],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--group',type=int,required=True);p.add_argument('tag');p.add_argument('maps',nargs='+')
    p.add_argument('--seed',type=int,default=961570);p.add_argument('--batch',type=int,default=16)
    p.add_argument('--epochs',type=int,default=2);p.add_argument('--workers',type=int,default=10)
    p.add_argument('--cycles',type=int,default=800);p.add_argument('--every',type=int,default=100)
    p.add_argument('--init');p.add_argument('--compile',action='store_true')
    c=p.parse_args()
    exe=D/('shield19.exe'if os.name=='nt'else 'shield19')
    if c.compile or not exe.exists():exe=compile_policy()
    bank=makepool()
    with ThreadPoolExecutor(c.workers)as t:list(t.map(launch,[(m,c,bank,exe) for m in c.maps]))


