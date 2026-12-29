"""Prepare working copies of local simulation and training tools for the V26 study."""
from pathlib import Path
import hashlib,shutil
D=Path(__file__).resolve().parent
R=D.parent
old=R.parent/'lab4-v25';od=old/'build'
for name in ['partners','coach','shared','act','rail']:
    if name!='rail':
        shutil.copytree(od/name,D/name,dirs_exist_ok=True)
    else:
        (D/'rail').mkdir(exist_ok=True)
        for s in (od/name).glob('*.cpp'):shutil.copy2(s,D/name/s.name)
for src in ['allow24','bench25','drive25','fork25','forkread25','exotic25','rollinfo25','relaymates','screen25','parity25','coastmates25','coachcoast25','locked25','tournament25','evidence25','seedmates']:
    shutil.copy2(od/(src+'.py'),D/(src+'.py'))
for src in ['terrain','self','rooms']:
    assert (R/src).is_dir()
for name in ['saffron','cedar']:
    shutil.copy2(old/'logs'/(name+'-locked.json'),R/'logs')
s=(od/'lab25.py').read_text(encoding='utf8').split('if __name__')[0]
s=s.replace("f048c3d69c3196b340e9fc383ff8e0b19967b047c8074b348ee1e7763a23b357","e20294d6e19d9175e2ceec650500f927a34ec2b63bc70afa964aca16a614080e")
s+="\nH=P/'lab4-v25'\nHD=H/'build'\n"
(D/'lab25.py').write_text(s,encoding='utf8')
from lab25 import *
assert archive(B)==ANCHOR
assert sha(H/'oj.zip')==ANCHOR
save(R/'logs/source.json',dict(label='V25 Harbor',source='Most recent user score attributed to V25, archive not supplied again',sha256=ANCHOR,oj=dict(overall=12.660,ci=[12.636,12.684],same=15.071,known=11.384,new=12.162),target=13.038))
p=D/'bench25.py'
s=p.read_text(encoding='utf8').replace('from patches25 import install','from patches26 import install')
s=s.replace("e.active,getattr(e,'mode25',-1)","e.active,getattr(e,'mode26',getattr(e,'mode25',-1))")
s=s.replace("getattr(e,'debug25',{})","dict(mode=getattr(e,'mode26',0),model=getattr(getattr(e,'score25',None),'policy',''),first=getattr(getattr(e,'score25',None),'first',-1),aux=getattr(e,'debug26',{}))")
s=s.replace("getattr(e,'hits25',0),getattr(e,'hits24',0)","getattr(e,'hits26',0),getattr(e,'hits25',0)")
s=s.replace("'core':list(RULES),","""'core':list(RULES),
      'past':['live64-96'],
      'meals':['pg24_'+str(i)for i in range(11,23)],
      'crew':['live44-96','live45-192','live46-192','live47-160','live44-0','live45-0','live46-0','live47-0'],
      'evolve':['live0-128','live1-160','live2-128','live3-96','live4-128','live5-160','live6-192','live64-96'],
      'long':['live40-96','live41-96','live42-128','live43-128','live32-96','live33-96','live34-96','live35-96','live38-128','live39-128'],
      'cold':['wide-3-200','scratch-1-96','wide-4-104','scratch-2-64','supply-1-168','serve-1-168'],""")
p.write_text(s,encoding='utf8')
p=D/'exotic25.py'
p.write_text(p.read_text(encoding='utf8').replace('from patches25 import install','from patches26 import install'),encoding='utf8')
p=D/'tournament25.py'
p.write_text(p.read_text(encoding='utf8').replace("key=root/'suite.json';save(key,f)","key=root/'suite.json'\n    if key.exists():assert read(key)==f\n    else:save(key,f)"),encoding='utf8')
print(ANCHOR,len(list((D/'partners').glob('*'))),available())
