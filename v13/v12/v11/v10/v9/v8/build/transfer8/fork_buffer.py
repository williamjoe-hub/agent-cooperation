from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'buffer8.py').read_text(encoding='utf-8-sig')
s=s.replace('            if held:\n                pass','''            if held:
                # Flush an existing slot before the next supply trip.
                bowl,b,ready=held
                for j,right,serve,finish,y in consume(k,t,b,bowl):
                    old=w if j else v
                    if (old>=3)!=bowl:continue
                    got=max(c+len(right),ready+feed)
                    end=got+len(serve)
                    if bowl:
                        end=max(end,old)+len(finish)
                        new=0
                    else:
                        new=old+1 if old!=2 else end+20
                    if end>400:continue
                    i1,i2=(v,new) if j else (new,w)
                    n2=n+bowl
                    retain=tuple((p,u) for p,u in slots if p!=b and u>a)
                    if got>=a:retain+=((b,got),)
                    node=prefix,((),right,serve,finish,a,got,end,b)
                    if n2>n and (n2,-end)>best[:2]:best=n2,-end,node
                    beam.append((a,end,s,y,i1,i2,retain,None,node,n2))''')
s=s.replace('width=84','width=110').replace('                    delay=0\n','')
s=s.replace('rank=max(placed,end)+.21*(placed+end)','rank=max(placed+5,end)+.32*(placed+end)').replace('.085*','.15*').replace('-4.0*n2','-1.5*n2')
s=s.replace('import walk,utility','import walk')
(p/'flush8.py').write_text(s,encoding='utf8')
