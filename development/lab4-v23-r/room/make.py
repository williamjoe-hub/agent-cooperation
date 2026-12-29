from pathlib import Path
import sys
p=Path(__file__).resolve().parent
orig=(p/'ablate23.py').read_text()
mode=int(sys.argv[1])
s=orig[:orig.index('class Monitor')].replace('MODE=1','')
s+='''class Monitor:
    def __init__(self):
        self.old=None
        self.stale=self.collisions=0
        self.last=4

    def observe(self,k,z,i):
        if self.old is not None:
            if self.old[2:]!=z[2:]:
                self.stale=self.collisions=0
            else:
                self.stale+=1
                if k.moves[self.old[i]][self.last]//4!=z[i]//4:self.collisions+=1
        self.old=z

    def proposal(self,k,z,i):
        if self.stale<20:return
        s=z[i];h=z[2+i]
'''
if mode in (9,10):
    s+='''        if self.collisions<2:return
        if h==9:
            if self.stale<SOUP:return
            p=min(k.goals,key=lambda t:k.dist[t][s])
            return k.first[p][s]
'''.replace('SOUP','28' if mode==10 else '20')
if mode==5:s+='        if self.stale<60 and self.collisions<2:return\n'
s+='        if h!=1'+(' and self.stale<55' if mode==9 else '')+':return\n'
s+='''        paths=topology(k)[1].get(s//4,())
        if len(paths)!=1:return
        targets=goals(k,h,z[4])
        if not targets or any(k.first[f][s]==5 for f in targets):return
        # No reachable passing bay on this side. Follow the only way out
        # without yielding the gained tile until the other cook finds a bay.
        a=paths[0][0][0]
        u=k.moves[s][a]
        if all(k.dist[f][u]<k.dist[f][s] for f in targets):return a

'''
s+=orig[orig.index('def choose('):]
(p/'room23.py').write_text(s)

