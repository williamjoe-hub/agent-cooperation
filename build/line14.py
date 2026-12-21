"""Model dispatch uses only visible stationary objects and individual episode observations."""
import numpy as np
from chef14 import weights
from dispatch13 import Team as Prior
from replan14 import upgrade,encode,eligible
from work13 import area

def load14(path):
    table={}
    with np.load(path,allow_pickle=False) as p:
        for key in p.files:
            if not key.startswith("board"):continue
            n=key[5:]
            board=tuple(map(tuple,p[key]))
            right=weights(p["B"+n])
            left=weights(p["A"+n]) if "A"+n in p else right
            table[board]=(int(p["mode"+n]),(left,right))
    return table

class Team(Prior):
    def pair(self,obs):
        t=obs['step']
        if (t==15 and self.k is not None and self.start==0 and t<len(self.actions)
                and eligible(self.k) and area(self.k) in (1,3)):
            tail=upgrade(self.k,encode(self.k,obs),400-t,self.option,self.actions[t:],4)
            self.actions=self.actions[:t]+tail
        return super().pair(obs)

