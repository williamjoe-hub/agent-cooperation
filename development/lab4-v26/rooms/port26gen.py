from pathlib import Path
s=Path('galley26.py').read_text()
s=s.replace('class Galley(Canto):','class Port(Canto):')
s=s.replace('    strong=False','    strong=True')
s=s.replace('if self.strong and self.pick==1','if self.pick==1')
s=s.replace('        if self.strong:target[1]=14','        target[1]=14')
s=s[:s.index('            if self.strong:')]+r'''            col=s//4%9;left=col<=2
            want=max(z[4][1]-20,0)
            if a==0 and hand==1:x=3.55-.21*d-1.45*(not need)-1.2*(need==1 and mate==3)
            if a==1 and not u and hand==3 and col==4:x=1.1-.2*d+.95*(mate==1 and q//4%9>=6)
            if a==2 and hand==1:x=((4.35 if l<=12 else 3.1) if l<=20 else -1.15)-.23*d-1.6*(mate==5)
            if a in (3,4) and hand==u:
                v=z[4][a-3]
                x=5.-(v-21)*.55-.21*d if u==3 else 6.2-max(v,d)*.25
                if a==4 and u==3:x+=.84
            if a==5 and hand==9:x=7.
            if 6<=a<=9:
                if hand==3 and left and not u and load<3:x=3.35-.29*d+.72*(want>load+1)+.4*(a in (6,8))-.6*load
                if hand==1 and u==3 and not left and need:x=4.45-.27*d+.87*(want>0)
                if hand==1 and u==5 and busy:x=3.8-.31*d
                if hand==1 and u==9:x=6.8-.28*d
            if a==10 and hand in (3,5):x=((-3.5 if need else -.2) if hand==3 else (-3.3 if busy else 2.))-.4*d
            if a==11 and hand==1 and u and (not left or u!=3 or c%9!=3):
                x=(7.5 if u==9 else (4.3 if busy and mate!=5 else -2.) if u==5 else 3.6 if need else -2.2)-.31*d
            if x>-20. and hit:x-=.8
'''+s[s.index('            h[a]=x;'):]
s=s.replace('self.empty>20','self.empty>27')
s=s.replace('        f.extend([0.]*(336-len(f)))','''        for b in (0,1):
            cell=z[b^i]//4;xx=cell%9
            f.extend(cell==c for c in (10,11,19,31,33,52,16,49))
            f.extend((xx<=2,xx>=6,cell>=46,xx==4,self.total[b][2]>0,self.total[b][4]>0,self.total[b][4]>1,self.total[b][5]>.9))
        f.extend([0.]*(368-len(f)))''')
s=s.replace('        return super().move(z,t)','''        if 0<=self.pick<12 and self.jam and self.still[1]<=3:
            k=self.k;i=self.i;s=z[i];q=z[i^1]//4;c=self.target[self.pick]
            r=paths(k,s).get(c,FAR)
            if r.first<4 and k.moves[s][r.first]//4==q and c not in paths(k,s,q):return r.first
        return super().move(z,t)''')
Path('port26.py').write_text(s)

