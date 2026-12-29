from pathlib import Path
src=Path('../base/atrium25.py').read_text()
before="""\"\"\"Public multiroom. Coordinate the two cooks using the order of shelf transfers.\"\"\"
import numpy as np
from option25 import paths,closest,FAR
from atrium25 import Canto,degree
from sprout25 import load,logits
from dynamics import encode

class Galley(Canto):
    strong=False
    policy=None
    prior_move=4
    def move(self,z,t):
        if self.strong and self.pick==1 and self.intent[1]!=dict(z[5]).get(14,0):return -1
        return super().move(z,t)
    def pick_task(self,z,t,p):
        u=self.move(z,t) if self.pick>=0 else -1
        if u>=0:return u
        x,h=self.features(z,t)
        y=logits(x,h,p)
        a=int(y.argmax())
        if ((self.tail>=3 and self.tail%4==3) or (self.empty>=28 and self.empty%5==3) or (self.blocked>=7 and t%5==0)):
            y[a]-=100
            alt=int(y.argmax())
            if h[alt]>-40:a=alt
        self.pick=a
        self.tick=t
        u=self.move(z,t)
        return u if u>=0 else 4
"""
s=src[src.index('    def menu('):src.index('    def move(')]
s=s.replace('enumerate(shelves(k))','enumerate((12,21,30,39))')
s=s.replace('        d=v=90','        if self.strong:target[1]=14;intent[1]=stock.get(14,0)\n        d=v=90')
a=s.index('            if a<2 and hand==1:');b=s.index('            h[a]=x;')
reg=s[a:b]+'''            if 6<=a<=9 and s//4%9<=2:
                if hand==3 and not u:x=2.25-.34*d-load*.4
                if hand==1 and u==3:x-=4.
            if 6<=a<=9 and s//4%9==4 and hand==1 and u==3 and z[4][1]>20:x+=1.
            if a in (2,5) and hand==1 and l<=20 and s//4%9==4 and mate!=5:x+=1.
'''
rule='''            if self.strong:
                col=s//4%9;left=col<=2
                if a==0 and hand==1:x=3.-.22*d
                if a==1 and not u and hand==3 and col<=4:x=3.9-.19*d-2.1*(z[4][0]<=20)
                if a==2 and hand==1 and l<=20 and mate!=5:x=(3.3 if t>342 else .05)-.23*d
                if a in (3,4) and hand==u:
                    v=z[4][a-3]
                    x=4.2-(v-21)*.53-.23*d if u==3 else 5.5-max(v,d)*.27
                if a==5 and hand==9:x=6.
                if 6<=a<=9:
                    if hand==3 and left and not u:x=4.45-.36*d-.34*load
                    if hand==1 and u==3 and not left and need:x=4.1-.34*d
                if a==10 and hand in (3,5):x=((-3. if need else -1.) if hand==3 else (-3. if busy else 2.))-.4*d
                if a==11 and hand==1 and u and (not left or u!=3 or c%9!=3):
                    x=(6.7 if u==9 else (2.5 if busy and mate!=5 else -2.) if u==5 else 1.4 if need else -1.)-.35*d
                if x>-20. and hit:x-=.72
            else:
'''
s=s[:a]+rule+''.join('    '+line+'\n'for line in reg.splitlines())+s[b:]
Path('galley26.py').write_text(before+s)


