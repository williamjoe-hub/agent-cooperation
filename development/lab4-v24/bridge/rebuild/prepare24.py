"""Population priors for the public stove planner. Never used by submission code."""
import sys, numpy as np
from pathlib import Path
D=Path(__file__).parent.resolve()
R=D.parent.parent if D.name=='rebuild' else D.parent
P=R.parent
V22=P/"lab4-v22" if not (R/"v22").exists() else R/"v22"
sys.path.insert(0,str(V22/"build"))
from input22 import makeboard,makepool,public,panel,P12,P13,P16,P17
def make():
    (D/"atlas.in").write_text(makeboard(public()[3])+'\n'+makepool()+'\n',encoding="utf8")
    with open(D/"atlas.nn","wb")as f:
        for name in ('neural','drift','sky','clerk','indigo','oak'):
            a=panel(name)
            if not hasattr(a,'weights'):a=panel('sous')
            for x in a.weights:np.asarray(x,'<f4').tofile(f)
            np.asarray([a.temperature,a.noise],'<f4').tofile(f)
    folders=[P17/'build/validation',P16/'build/validation',P12/'build/drift12',P13/'build/independent',P13/'build/validation']
    candidates=[P17/'build/validation'/f'trial{j}'for j in (1,3,4,6)]
    folders=[p for p in folders+candidates if (p/'rl3.npz').exists()]
    with open(D/"atlas.pg","wb")as f:
        np.asarray([len(folders)],'i').tofile(f)
        for p in folders:
            with np.load(p/'rl3.npz')as weights:
                for key in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'):
                    weights[key].astype('f').tofile(f)
    print('Training partners',folders)
if __name__=='__main__':make()
