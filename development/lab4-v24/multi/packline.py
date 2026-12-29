"""Development script generating the independent delivery and shelf response module."""
from pathlib import Path
D=Path(__file__).resolve().parent
src=(D/'corridor24.py').read_text(encoding='utf8').split('def decide(')[0]
src+='\nfrom robust import journeys\n'
s=(D/'shelf24.py').read_text(encoding='utf8').split('WALL=')[1].split('def choose(')[0]
s='WALL='+s
s=s.replace('        self.timer=0\n','').replace('        self.batch=0\n','')
s=s.replace('def act(self,k,z,i,r,mode,t):','def act(self,k,z,i,r,t):')
s=s.split('            if mode>=10')[0]+'''            if self.room>9:return
            self.focus=True
        if stock:self.focus=True
'''+s.split('        if stock:self.focus=True\n')[1]
s=s.replace(' and mode%10 not in (1,3,5)','')
s=s.replace('if left and len(stock)<limit and self.supply<17 and self.lock<5 or (\n                    left and len(stock)<limit and self.supply<17 and b%9>=5):','if left and len(stock)<limit and self.supply<17 and (self.lock<5 or b%9>=5):')
src+=s
x='class Gap:'+(D/'unplug24.py').read_text(encoding='utf8').split('class Gap:')[1].split('            if m in (1,5,8):')[0]
x=x.replace('def resolve(self,k,z,i,r,m):','def resolve(self,k,z,i,r):')
x+='''            sit=(52,51,40)[(self.noticed-1)%3]
            c=58
            if self.give>7 and h==1 and c not in items and len(items)<3:
                return k.first[61][s]
            if h==5 and c not in items:
                for pose,seq in journeys(k,s,-1).get(c,()):
                    if pose//4 in (49,40,50):return seq[0]
            if self.give>8:
                if p==sit:return 4
                return k.first[{52:61,51:60,40:41}[sit]][s]
            if 1<=self.give<=8:return k.first[9][s]

'''
src+=x
src+=(D/'routing24.py').read_text(encoding='utf8')
(D/'delivery24.py').write_text(src,encoding='utf8')
