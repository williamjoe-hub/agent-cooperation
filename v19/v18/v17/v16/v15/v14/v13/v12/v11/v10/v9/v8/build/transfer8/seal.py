from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'flush8.py').read_text()
s=s.replace('from dynamics import step,encode','from dynamics import encode').replace('def solve(k,state,h,opt):','def pipeline(k,state,h):')
s=s.replace('    arrival,_=walk(k,state[1-feed],b)','    if state[2+feed]==3:travel=()\n    arrival,_=walk(k,state[1-feed],b)').replace('))[:400]', '))[:h]')
s=s.replace('            # At each depth the total number of production and collection\n                    # actions varies. Normalize the score by the number consumed.\n                    rank', '            # Rank production and pickup jointly, with a penalty for unfinished pots.\n                    rank')
s+='''
@lru_cache(128)
def candidate(k,z,path,opt):
    q=pipeline(k,z,399)
    if q and realized(k,z,q,399,opt)>realized(k,z,path,399,opt):return q
    return path

class Team(Previous):
    def pair(self,obs):
        if self.k is not None and self.start==0 and obs['step']==1 and len(self.actions)>1:
            k=self.k
            if k.bridge and len(k.pots)==2 and len(k.onions)==len(k.plates)==len(k.goals)==1:
                z=encode(k,obs)
                i=int(z[1] in k.feed)
                if z[2+i] in (1,3) and z[3-i]==1 and z[4:]==((23,23),()):
                    self.actions=self.actions[:1]+candidate(k,z,self.actions[1:],self.option)
        return super().pair(obs)
'''
(p/'handoff8.py').write_text(s,encoding='utf8')
s=(p/'verify_transfer.py').read_text(encoding='utf-8-sig').replace('import transfer8','import handoff8 as transfer8').replace('FAMILIES','("handoff",)').replace('transfer8.py','handoff8.py').replace('["transfer8"]','["handoff8"]')
(p/'verify_hand.py').write_text(s,encoding='utf8')
