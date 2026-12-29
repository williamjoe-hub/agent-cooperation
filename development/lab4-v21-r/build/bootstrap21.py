from pathlib import Path
import re,shutil
D=Path(__file__).resolve().parent
R=D.parent
B=R.parent/'lab4-v20-r'/'build'
def put(name,s): (D/(name+'21.py')).write_bytes(s.encode())
def old(name):return (B/(name+'20.py')).read_text(encoding='utf8')
s=old('lab').replace('Twelfth','Thirteenth').replace("P19=R/'v19' if (R/'v19').exists()", "P20=R/'v20' if (R/'v20').exists() else R.parent/'lab4-v20-r'\nP19=P20/'v19' if (P20/'v19').exists()")
s=s.replace('lagoon','fjord').replace('lime','apricot').replace('quartz','jasper')
s=s.replace('def panel(name):',"""def panel(name):
    if name in ('lagoon','lime','quartz'):
        sys.path.insert(0,str(P20/'build'))
        from lab20 import peer as prev20
        return prev20(name)""")
s=s.replace('415699','529178').replace('827365','829141').replace('3671827','29018371').replace('925321','1217321')
put('lab',s)
for n in ['run','scores','pinned','isolate','recheck','cost','timecheck','hold','outside','rooms','checkpg','locked','repeat','other','total','replays','test','agents','input']:
 s=old(n)
 for name in ('lab','run','scores','pinned','isolate','recheck','checkpg','locked','total','cold','cost','test','agents'):
    s=s.replace(name+'20',name+'21')
 if n in ['run','pinned','scores','cost','timecheck']:
    s=s.replace("('lagoon','lime','quartz')","('fjord','apricot','jasper')").replace('lagoon','fjord').replace('lime','apricot').replace('quartz','jasper')
    s=s.replace('925321','1217321').replace('955841','1235841').replace('827375','829151')
    if n in ('scores','pinned'):s=s.replace('v20','v21').replace('V18 accelerated','V20-R')
 if n in ('hold','outside','rooms'):
    s=s.replace('603425','633726').replace('603483','634794').replace('4870912','5718812').replace('4870928','5718828').replace("['oak','lagoon','lime','quartz'","['oak','fjord','apricot','jasper'").replace('Executor(8)','Executor(5)')
 if n in ('checkpg','repeat','locked','other','total','replays'):
    s=s.replace('19,20','20,21').replace('(19,)','(OLD,)').replace('(20,)','(21,)').replace('(OLD,)','(20,)').replace("19:R/'base',20:R/'src'","20:R/'base',21:R/'src'").replace("if '20' in sys.argv", "if '21' in sys.argv").replace('ver==19','ver==20')
    if n in ('checkpg','repeat','locked','other'):
        s=re.sub(r'\b[1-9][0-9]{6,7}\b',lambda m:str(int(m.group())+3742917),s)
        s=s.replace("if '--stage' in sys.argv:ph.TAGS[19]=R/'renew/src'",'')
    if n=='total':
        s=s.replace("'blind-','reserve-',",'').replace("x[1] in (5,6)","x[1] in (15,16,17,18)")
 if n=='agents':
    s=s.replace("    if name.startswith('hist'):", """    if name.startswith('recent'):
        sys.path.insert(0,str(P12/'build/drift12'))
        import fixed
        fixed.D=P20/'build/validation'
        if name!='recent0':fixed.D/='trial'+name[6:]
        return fixed.Fixed('adjusted',int(m),s,r)
    if name.startswith('hist'):""")
 if n=='test':s=s.replace('other20x','options21')
 put(n,s)
for name in ('peer19.h','dense19.h','motion20.h'):
 shutil.copyfile(B/name,D/name)


