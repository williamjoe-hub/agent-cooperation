from train14 import *
def makecpp():
    x=(D/'ppo14.cpp').read_text(encoding='utf-8-sig')
    x=x.replace('struct Row:Input','''#include "mixture14.h"
struct Row:Input''').replace('Contender other','Mix other')
    x=x.replace('net.setup();','net.setup();readpg(path+".bin");').replace('j%(peers+1)','j%(countpg+2)').replace('rate=.00115f','rate=.00069f')
    (D/'stress14.cpp').write_text(x,encoding='utf8')
def run(args):
    m,c,bank,exe=args
    path=D/'train'/(c.tag+m+'.bin')
    paths=[P12/'build/drift12',P12/'build/drift12/holdout',P13/'build/independent']
    with path.open('wb')as f:
        np.asarray([len(paths)*2],'i').tofile(f)
        for root in paths:
            for net in ('rl','map'):
                with np.load(root/(net+m+'.npz'))as p:
                    for name in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'):
                        p[name].astype('f').tofile(f)
    launch(args)
    fn=path.with_suffix('.json');d=read(fn)
    d.update(models=sha(path),program=sha(D/'stress14.cpp'),library=sha(D/'mixture14.h'))
    save(fn,d)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=791223);p.add_argument('--batch',type=int,default=16)
    p.add_argument('--epochs',type=int,default=2);p.add_argument('--workers',type=int,default=7)
    p.add_argument('--cycles',type=int,default=2100);p.add_argument('--every',type=int,default=350)
    p.add_argument('--init',default='chef#-1600');p.add_argument('--tag',default='stress')
    c=p.parse_args()
    makecpp();exe=compile_policy('stress14')
    bank=makepool()
    with ThreadPoolExecutor(c.workers)as t:list(t.map(run,[(m,c,bank,exe) for m in ('1','3','4','5','6','7','9')]))
