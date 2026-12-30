from pathlib import Path
P=Path(__file__).parent
x=(P/'marshtrain30.py').read_text()
x=x[:x.index('from marshgpu30')] + '''from odysseytrain30 import parameters,learn_batch,pref
from odysseygpu30 import Trainer,model_split
import mingle30 as mix
''' + x[x.index('def train(cfg)'):]
x=x.replace("    if cfg.profile=='general':","""    if cfg.profile=='corridor':
        # PPO specialists and their older, noisier versions are primary here.
        from oartrain30 import pool
        from greedyfit30 import roster
        hard=roster(cfg.m,'pure');middle=roster(cfg.m,'mid')
        others=list(dict.fromkeys([t for t in pool(cfg.m,'strong') if allowed(cfg.m,t)]))
        extra=list(dict.fromkeys(others+names))
        rng.shuffle(extra)
        for u in hard+middle: assert u in names or allowed(cfg.m,u)
        group=hard*5+middle*3+[names[i] for i in slots[::5]]+extra[:46]+mix.students()
        # This is only a training pool; every external policy must pass the exclusion checks.
        assert all(allowed(cfg.m,u)for u in group if not u.startswith(('stu','tut')))
    elif cfg.profile=='general':""")
x=x.replace("'marshtrain30.py','marshgpu30.py'", "'odypub30.py','makeodypub30.py','odysseytrain30.py','odysseygpu30.py','odysseygrad30.cu','odysseyroll30.cu','odyssey30.h','wake30.h','rally30.py','greedyfit30.py','oartrain30.py'")
x=x.replace('paired=cfg.branch>0 and j%cfg.branch==0','paired=rng.random()<cfg.freq')
x=x.replace('copies=cfg.copies if paired else 1','copies=cfg.copies if paired else (cfg.twins if rng.random()<cfg.shared else 1)')
x=x.replace('span=cfg.span if paired else 0','span=int(rng.choice(cfg.lengths)) if paired else 0')
x=x.replace('eta=eta,shape=cfg.shape','greedy=2 if paired else 0,eta=eta,shape=cfg.shape')
x=x.replace('        n,metrics=learn_batch(','''        if paired:n,metrics=pref.learn_rank(net,out,cfg,rng,span,copies,rate)
        else:n,metrics=learn_batch(''')
x=x.replace('    arg=parser()',"""    arg=parser()
    pref.extend(arg)
    arg.add_argument('--twins',type=int,default=3)
    arg.add_argument('--shared',type=float,default=.56)""")
(P/'odypub30.py').write_text(x)

